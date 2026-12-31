//! GPU inference of the learned pressure network (`nf_neural::net::Net`, weights `.nfw`) as a `NeuralPass`.
//!
//! The CPU `Net::forward` is the reference. The pass reads `g.label, g.bx, g.by, g.bz, g.d` and the warm start
//! `g.q`, normalises on the GPU (`max|D|` over FLUID cells and the maximum live face coefficient through one
//! atomic-max reduction), runs the U-Net and writes the rescaled, fluid-masked `q` into `g.q`.
//!
//! Layout: every activation tensor is channel-last `array<vec4<f32>>` (`cell * C4 + c4`), so a 3x3x3 convolution
//! is a loop over taps and input vec4s with one `vec4` FMA per (input component, output vec4). All channel counts
//! are multiples of 4 (the 10 input channels are padded to 12 with zero weights). The decoder convolution reads
//! the skip tensor and the coarser tensor through nearest upsampling directly (no concat or upsample tensor).
//! Dimensions are padded up to a multiple of `2^(levels-1)`; padded cells are SOLID-like (all-zero features), the
//! output is written for the real cells only. Every dimension, channel count and weight offset is baked into
//! the generated WGSL, so a `GpuNet` is built for one domain size.
use crate::mac::MacBuffers;
use crate::projection::NeuralPass;
use nf_core::{Gpu, GpuTimer};
use nf_neural::net::{Net, SLOPE};
use std::fmt::Write as _;
use std::sync::Arc;
use wgpu::{Buffer, CommandEncoder, ComputePipeline};

/// Weights of the budget network, embedded in the binary.
pub const EMBEDDED_BUDGET: &[u8] = include_bytes!("../../nf_neural/weights/pressure.nfw");
/// Weights of the large network, embedded in the binary.
pub const EMBEDDED_LARGE: &[u8] = include_bytes!("../../nf_neural/weights/pressure_large.nfw");

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum Variant {
    #[default]
    Direct,
}
impl Variant {
    pub fn current() -> Variant {
        Variant::Direct
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NeuralError {
    /// The network has a channel count that is not a multiple of 4 or an input channel count other than 10.
    Unsupported,
}

#[derive(Clone, Copy)]
enum B {
    Weights(usize),
    Stats,
    Tens(usize),
    Label,
    Bx,
    By,
    Bz,
    D,
    Q,
    Skip,
}

struct Step {
    name: String,
    pipe: ComputePipeline,
    groups: [u32; 3],
    bufs: Vec<B>,
    bind: Option<wgpu::BindGroup>,
    flops: f64,
}

pub struct GpuNet {
    gpu: Arc<Gpu>,
    dims: [u32; 3],
    pdims: [u32; 3],
    lw: Vec<Buffer>,
    stats: Buffer,
    tens: Vec<Buffer>,
    steps: Vec<Step>,
    bound: Option<(Buffer, Buffer, Buffer)>,
    pub macs_per_cell: f64,
    timer: Option<GpuTimer>,
}

#[derive(Clone, Copy)]
struct Ten {
    level: usize,
    c4: usize,
}

enum Op {
    Conv {
        layer: usize,
        a: usize,
        b: Option<usize>,
        out: usize,
        act: bool,
        level: usize,
    },
    Pool {
        src: usize,
        dst: usize,
        level: usize,
    },
    Out {
        layer: usize,
        a: usize,
    },
}

fn plan(net: &Net) -> Result<(Vec<Ten>, Vec<Op>), NeuralError> {
    let cfg = &net.cfg;
    if cfg.in_ch != 10 || cfg.widths.iter().any(|w| w % 4 != 0) || cfg.up_mode != 0 {
        return Err(NeuralError::Unsupported);
    }
    let lv = cfg.levels();
    let mut tens = vec![Ten { level: 0, c4: 3 }];
    let mut ops = vec![];
    let mut cur = 0usize;
    let mut layer = 0usize;
    let mut skips = vec![];
    for l in 0..lv {
        if l > 0 {
            tens.push(Ten {
                level: l,
                c4: tens[cur].c4,
            });
            ops.push(Op::Pool {
                src: cur,
                dst: tens.len() - 1,
                level: l,
            });
            cur = tens.len() - 1;
        }
        for _ in 0..cfg.enc_convs[l] {
            tens.push(Ten {
                level: l,
                c4: cfg.widths[l] / 4,
            });
            ops.push(Op::Conv {
                layer,
                a: cur,
                b: None,
                out: tens.len() - 1,
                act: true,
                level: l,
            });
            layer += 1;
            cur = tens.len() - 1;
        }
        skips.push(cur);
    }
    for l in (0..lv - 1).rev() {
        for k in 0..cfg.dec_convs[l] {
            tens.push(Ten {
                level: l,
                c4: cfg.widths[l] / 4,
            });
            let out = tens.len() - 1;
            if k == 0 {
                ops.push(Op::Conv {
                    layer,
                    a: skips[l],
                    b: Some(cur),
                    out,
                    act: true,
                    level: l,
                });
            } else {
                ops.push(Op::Conv {
                    layer,
                    a: cur,
                    b: None,
                    out,
                    act: true,
                    level: l,
                });
            }
            layer += 1;
            cur = out;
        }
    }
    ops.push(Op::Out { layer, a: cur });
    if layer + 1 != net.layers.len() {
        return Err(NeuralError::Unsupported);
    }
    Ok((tens, ops))
}

/// The weights as the kernels read them: the vec4s, per layer the offsets `(weights, bias)` inside its own buffer,
/// and each layer's range in the vec4s.
#[expect(clippy::type_complexity)]
fn pack_weights(net: &Net) -> (Vec<[f32; 4]>, Vec<(usize, usize)>, Vec<(usize, usize)>) {
    // weights, repacked: per layer bias (co4 vec4) then [tap][ci][co4] vec4
    let mut wv: Vec<[f32; 4]> = vec![];
    let mut offs = vec![];
    let mut ranges: Vec<(usize, usize)> = vec![];
    for (li, l) in net.layers.iter().enumerate() {
        let start = wv.len();
        if l.cout == 1 {
            // final 1x1 layer: bias vec4, then cin/4 vec4 of weights
            let b_off = wv.len();
            wv.push([net.theta[l.b_off], 0.0, 0.0, 0.0]);
            let w_off = wv.len();
            for c in 0..l.cin / 4 {
                let w = &net.theta[l.w_off..l.b_off];
                wv.push([w[4 * c], w[4 * c + 1], w[4 * c + 2], w[4 * c + 3]]);
            }
            offs.push((w_off - start, b_off - start));
            ranges.push((start, wv.len()));
            continue;
        }
        let co4 = l.cout / 4;
        let cinp = if li == 0 { 12 } else { l.cin };
        let b_off = wv.len();
        for o in 0..co4 {
            let b = &net.theta[l.b_off..l.b_off + l.cout];
            wv.push([b[4 * o], b[4 * o + 1], b[4 * o + 2], b[4 * o + 3]]);
        }
        let w_off = wv.len();
        let taps = if l.k == 3 { 27 } else { 1 };
        let w = &net.theta[l.w_off..l.b_off];
        for t in 0..taps {
            for ci in 0..cinp {
                for o in 0..co4 {
                    let mut v = [0.0f32; 4];
                    for j in 0..4 {
                        if ci < l.cin {
                            v[j] = w[((4 * o + j) * l.cin + ci) * taps + t];
                        }
                    }
                    wv.push(v);
                }
            }
        }
        offs.push((w_off - start, b_off - start));
        ranges.push((start, wv.len()));
    }
    (wv, offs, ranges)
}

/// One kernel of a network's step list.
struct StepSource {
    name: String,
    src: String,
    groups: [u32; 3],
    bufs: Vec<B>,
    flops: f64,
}

/// The kernels of `net` over `dims` cells (padded: `pdims`), in the order they run. `fuse0` puts the input assembly
/// into the first convolution.
#[expect(clippy::too_many_arguments)]
fn step_sources(
    net: &Net,
    dims: [u32; 3],
    pdims: [u32; 3],
    tens_d: &[Ten],
    ops: &[Op],
    offs: &[(usize, usize)],
    wn: &[usize],
    fuse0: bool,
) -> Vec<StepSource> {
    let g3 = |d: [u32; 3]| [d[0].div_ceil(8), d[1].div_ceil(4), d[2].div_ceil(4)];
    let mut steps = vec![];
    let n = dims[0] as u64 * dims[1] as u64 * dims[2] as u64;
    steps.push(StepSource {
        name: "stats".into(),
        src: gen_stats(dims),
        groups: [(n as u32).div_ceil(256), 1, 1],
        bufs: vec![B::Label, B::Bx, B::By, B::Bz, B::D, B::Stats],
        flops: 0.0,
    });
    if !fuse0 {
        steps.push(StepSource {
            name: "input".into(),
            src: gen_input(dims, pdims),
            groups: g3(pdims),
            bufs: vec![
                B::Label,
                B::Bx,
                B::By,
                B::Bz,
                B::D,
                B::Q,
                B::Stats,
                B::Tens(0),
            ],
            flops: 0.0,
        });
    }
    for op in ops {
        match *op {
            Op::Conv {
                layer,
                a,
                b,
                out,
                act,
                level,
            } => {
                let l = &net.layers[layer];
                let d = lvl(pdims, level);
                let cg = ConvGen {
                    wn: wn[layer],
                    d,
                    ca: tens_d[a].c4,
                    cb: b.map(|b| tens_d[b].c4).unwrap_or(0),
                    co: l.cout / 4,
                    w_off: offs[layer].0,
                    b_off: offs[layer].1,
                    act,
                    split: split_for(d, l.cout / 4),
                    block: block_for(d, l.cout / 4),
                    fused: None,
                };
                let mut cg = cg;
                if layer == 0 && fuse0 {
                    cg.fused = Some(dims);
                }
                let nm = format!("conv{layer} L{level} {}->{}", 4 * (cg.ca + cg.cb), l.cout);
                steps.push(StepSource {
                    name: nm.clone(),
                    src: gen_conv(&cg),
                    groups: if cg.block != [1, 1, 1] {
                        [
                            d[0].div_ceil(8 * cg.block[0]),
                            d[1].div_ceil(4 * cg.block[1]),
                            d[2].div_ceil(4 * cg.block[2]),
                        ]
                    } else if cg.split {
                        [
                            d[0].div_ceil(8),
                            d[1].div_ceil(4),
                            d[2].div_ceil(4) * cg.co as u32,
                        ]
                    } else {
                        g3(d)
                    },
                    bufs: if cg.fused.is_some() {
                        vec![
                            B::Weights(layer),
                            B::Label,
                            B::Bx,
                            B::By,
                            B::Bz,
                            B::D,
                            B::Q,
                            B::Stats,
                            B::Tens(out),
                        ]
                    } else {
                        vec![
                            B::Weights(layer),
                            B::Tens(a),
                            b.map(B::Tens).unwrap_or(B::Skip),
                            B::Tens(out),
                        ]
                    },
                    flops: 2.0
                        * (d[0] * d[1] * d[2]) as f64
                        * (27 * 4 * (cg.ca + cg.cb) * l.cout) as f64,
                });
            }
            Op::Pool { src, dst, level } => {
                let fine = lvl(pdims, level - 1);
                let crs = lvl(pdims, level);
                steps.push(StepSource {
                    name: format!("pool L{}->L{level}", level - 1),
                    src: gen_pool(fine, tens_d[src].c4),
                    groups: g3(crs),
                    bufs: vec![B::Tens(src), B::Tens(dst)],
                    flops: 0.0,
                });
            }
            Op::Out { layer, a } => {
                steps.push(StepSource {
                    name: "out".into(),
                    src: gen_out(
                        dims,
                        pdims,
                        tens_d[a].c4,
                        offs[layer].0,
                        offs[layer].1,
                        wn[layer],
                    ),
                    groups: g3(dims),
                    bufs: vec![B::Weights(layer), B::Tens(a), B::Label, B::Stats, B::Q],
                    flops: 0.0,
                });
            }
        }
    }
    steps
}

fn lvl(d: [u32; 3], l: usize) -> [u32; 3] {
    [d[0] >> l, d[1] >> l, d[2] >> l]
}

const VEC: [&str; 4] = ["x", "y", "z", "w"];

const SANITIZE: &str = r#"
fn lab_at(i: i32) -> u32 { return lab[u32(i)]; }
// the six sanitised face coefficients of cell (x,y,z): a face counts only with b > 0 and a FLUID cell on a side
fn betas(x: i32, y: i32, z: i32, fl: bool) -> array<f32, 6> {
  let i = x + NX * (y + NY * z);
  let fx = x + (NX + 1) * (y + NY * z);
  let fy = x + NX * (y + (NY + 1) * z);
  var o = array<f32, 6>(0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
  var b = bx[u32(fx)];
  if (b > 0.0 && (fl || (x > 0 && lab_at(i - 1) == 1u))) { o[0] = b; }
  b = bx[u32(fx + 1)];
  if (b > 0.0 && (fl || (x + 1 < NX && lab_at(i + 1) == 1u))) { o[1] = b; }
  b = by[u32(fy)];
  if (b > 0.0 && (fl || (y > 0 && lab_at(i - NX) == 1u))) { o[2] = b; }
  b = by[u32(fy + NX)];
  if (b > 0.0 && (fl || (y + 1 < NY && lab_at(i + NX) == 1u))) { o[3] = b; }
  b = bz[u32(i)];
  if (b > 0.0 && (fl || (z > 0 && lab_at(i - NX * NY) == 1u))) { o[4] = b; }
  b = bz[u32(i + NX * NY)];
  if (b > 0.0 && (fl || (z + 1 < NZ && lab_at(i + NX * NY) == 1u))) { o[5] = b; }
  return o;
}
"#;

fn consts(d: [u32; 3]) -> String {
    format!(
        "const NX: i32 = {}; const NY: i32 = {}; const NZ: i32 = {};\n",
        d[0], d[1], d[2]
    )
}

fn gen_stats(d: [u32; 3]) -> String {
    let n = d[0] * d[1] * d[2];
    format!(
        "{}const N: u32 = {n}u;
@group(0) @binding(0) var<storage, read> lab: array<u32>;
@group(0) @binding(1) var<storage, read> bx: array<f32>;
@group(0) @binding(2) var<storage, read> by: array<f32>;
@group(0) @binding(3) var<storage, read> bz: array<f32>;
@group(0) @binding(4) var<storage, read> dd: array<f32>;
@group(0) @binding(5) var<storage, read_write> mx: array<atomic<u32>>;
{SANITIZE}
var<workgroup> sd: array<f32, 256>;
var<workgroup> sb: array<f32, 256>;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) g: vec3<u32>, @builtin(local_invocation_index) li: u32) {{
  var vd = 0.0; var vb = 0.0;
  if (g.x < N) {{
    let i = i32(g.x);
    let x = i % NX; let y = (i / NX) % NY; let z = i / (NX * NY);
    let fl = lab[g.x] == 1u;
    if (fl) {{ vd = abs(dd[g.x]); }}
    let b = betas(x, y, z, fl);
    vb = max(max(max(b[0], b[1]), max(b[2], b[3])), max(b[4], b[5]));
  }}
  sd[li] = vd; sb[li] = vb;
  workgroupBarrier();
  for (var s = 128u; s > 0u; s = s >> 1u) {{
    if (li < s) {{ sd[li] = max(sd[li], sd[li + s]); sb[li] = max(sb[li], sb[li + s]); }}
    workgroupBarrier();
  }}
  if (li == 0u) {{ atomicMax(&mx[0], bitcast<u32>(sd[0])); atomicMax(&mx[1], bitcast<u32>(sb[0])); }}
}}
",
        consts(d)
    )
}

const NORM: &str = r#"
fn sd_of() -> f32 { let v = bitcast<f32>(mx[0]); if (v > 0.0) { return v; } return 1.0; }
fn bmax_of() -> f32 { let v = bitcast<f32>(mx[1]); if (v > 0.0) { return v; } return 1.0; }
"#;

/// Input assembly on the padded domain (`pd`) from the real one (`d`).
fn gen_input(d: [u32; 3], pd: [u32; 3]) -> String {
    format!(
        "{}const PX: i32 = {}; const PY: i32 = {}; const PZ: i32 = {};
@group(0) @binding(0) var<storage, read> lab: array<u32>;
@group(0) @binding(1) var<storage, read> bx: array<f32>;
@group(0) @binding(2) var<storage, read> by: array<f32>;
@group(0) @binding(3) var<storage, read> bz: array<f32>;
@group(0) @binding(4) var<storage, read> dd: array<f32>;
@group(0) @binding(5) var<storage, read> qp: array<f32>;
@group(0) @binding(6) var<storage, read> mx: array<u32>;
@group(0) @binding(7) var<storage, read_write> dst: array<vec4<f32>>;
{NORM}{SANITIZE}
@compute @workgroup_size(8, 4, 4)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {{
  let x = i32(g.x); let y = i32(g.y); let z = i32(g.z);
  if (x >= PX || y >= PY || z >= PZ) {{ return; }}
  let o = u32(x + PX * (y + PY * z)) * 3u;
  if (x >= NX || y >= NY || z >= NZ) {{
    dst[o] = vec4<f32>(0.0); dst[o + 1u] = vec4<f32>(0.0); dst[o + 2u] = vec4<f32>(0.0);
    return;
  }}
  let i = x + NX * (y + NY * z);
  let l = lab[u32(i)];
  let fl = l == 1u;
  let sd = sd_of(); let bm = bmax_of();
  let inv_b = 1.0 / bm;
  let qs = 1.0 / (sd / bm);
  var dn = 0.0; var qn = 0.0;
  if (fl) {{ dn = dd[u32(i)] / sd; qn = qp[u32(i)] * qs; }}
  let b = betas(x, y, z, fl);
  dst[o] = vec4<f32>(dn, qn, b[0] * inv_b, b[1] * inv_b);
  dst[o + 1u] = vec4<f32>(b[2] * inv_b, b[3] * inv_b, b[4] * inv_b, b[5] * inv_b);
  dst[o + 2u] = vec4<f32>(select(0.0, 1.0, l == 0u), select(0.0, 1.0, fl), 0.0, 0.0);
}}
",
        consts(d),
        pd[0],
        pd[1],
        pd[2]
    )
}

struct ConvGen {
    /// vec4 count of this layer's weight buffer
    wn: usize,
    d: [u32; 3],
    /// vec4 count per cell of tensor A and B (0 = none)
    ca: usize,
    cb: usize,
    co: usize,
    w_off: usize,
    b_off: usize,
    act: bool,
    /// one thread per (cell, output vec4): more threads for the small coarse levels
    split: bool,
    /// outputs per thread (1,1,1 = one cell)
    block: [u32; 3],
    /// real (unpadded) domain dims when the input assembly is fused into this (first) layer
    fused: Option<[u32; 3]>,
}

/// Declaration of the weights `W`: a uniform array (constant cache, operands of the FMAs) when it fits 64 KiB, else storage.
fn wdecl(wn: usize) -> String {
    if wn * 16 <= 65536 && std::env::var_os("NF_WEIGHTS_STORAGE").is_none() {
        format!("@group(0) @binding(0) var<uniform> W: array<vec4<f32>, {wn}>;\n")
    } else {
        "@group(0) @binding(0) var<storage, read> W: array<vec4<f32>>;\n".to_string()
    }
}

fn gen_conv(c: &ConvGen) -> String {
    if c.block != [1, 1, 1] {
        return gen_conv_blocked(c);
    }
    let (ca, cb, co) = (c.ca, c.cb, c.co);
    let cin = 4 * (ca + cb);
    let split = c.split;
    let mut s = String::new();
    let _ = writeln!(
        s,
        "{}const BNX: i32 = {}; const BNY: i32 = {};",
        consts(c.d),
        c.d[0] / 2,
        c.d[1] / 2
    );
    let zp = c.d[2].div_ceil(4) * 4;
    s.push_str(&wdecl(c.wn));
    s.push_str(
        "@group(0) @binding(1) var<storage, read> SA: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> SB: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> DST: array<vec4<f32>>;
@compute @workgroup_size(8, 4, 4)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  let x = i32(g.x); let y = i32(g.y);
",
    );
    if split {
        let _ = writeln!(s, "  let z = i32(g.z % {zp}u); let o = g.z / {zp}u;");
    } else {
        s.push_str("  let z = i32(g.z);\n");
    }
    s.push_str("  if (x >= NX || y >= NY || z >= NZ) { return; }\n");
    if split {
        let _ = writeln!(s, "  var a = W[{}u + o];", c.b_off);
    } else {
        for o in 0..co {
            let _ = writeln!(s, "  var a{o} = W[{}u];", c.b_off + o);
        }
    }
    let _ = writeln!(s, "  for (var t = 0u; t < 27u; t = t + 1u) {{");
    s.push_str(
        "    let xx = x + i32(t % 3u) - 1; let yy = y + i32((t / 3u) % 3u) - 1; let zz = z + i32(t / 9u) - 1;
    if (xx < 0 || yy < 0 || zz < 0 || xx >= NX || yy >= NY || zz >= NZ) { continue; }
",
    );
    let _ = writeln!(s, "    let wb = {}u + t * {}u;", c.w_off, cin * co);
    let fma = |s: &mut String, name: &str, ch: usize| {
        // ch = input channel index inside the concatenated tensor (c4 * 4 + k)
        let k = ch % 4;
        if split {
            let _ = writeln!(
                s,
                "    a = fma(W[wb + {}u + o], vec4<f32>({name}.{}), a);",
                ch * co,
                VEC[k]
            );
        } else {
            for o in 0..co {
                let _ = writeln!(
                    s,
                    "    a{o} = fma(W[wb + {}u], vec4<f32>({name}.{}), a{o});",
                    ch * co + o,
                    VEC[k]
                );
            }
        }
    };
    if ca > 0 {
        let _ = writeln!(s, "    let ca = u32(xx + NX * (yy + NY * zz)) * {ca}u;");
        for c4 in 0..ca {
            let _ = writeln!(s, "    let xa{c4} = SA[ca + {c4}u];");
            for k in 0..4 {
                fma(&mut s, &format!("xa{c4}"), c4 * 4 + k);
            }
        }
    }
    if cb > 0 {
        let _ = writeln!(
            s,
            "    let cb = u32((xx >> 1u) + BNX * ((yy >> 1u) + BNY * (zz >> 1u))) * {cb}u;"
        );
        for c4 in 0..cb {
            let _ = writeln!(s, "    let xb{c4} = SB[cb + {c4}u];");
            for k in 0..4 {
                fma(&mut s, &format!("xb{c4}"), (ca + c4) * 4 + k);
            }
        }
    }
    s.push_str("  }\n");
    if split {
        let _ = writeln!(s, "  let oi = u32(x + NX * (y + NY * z)) * {co}u + o;");
        if c.act {
            let _ = writeln!(
                s,
                "  DST[oi] = select(a, a * {SLOPE:?}, a < vec4<f32>(0.0));"
            );
        } else {
            s.push_str("  DST[oi] = a;\n");
        }
    } else {
        let _ = writeln!(s, "  let oi = u32(x + NX * (y + NY * z)) * {co}u;");
        for o in 0..co {
            if c.act {
                let _ = writeln!(
                    s,
                    "  DST[oi + {o}u] = select(a{o}, a{o} * {SLOPE:?}, a{o} < vec4<f32>(0.0));"
                );
            } else {
                let _ = writeln!(s, "  DST[oi + {o}u] = a{o};");
            }
        }
    }
    s.push_str("}\n");
    s
}

/// Register-blocked convolution: each thread produces a `block` of output cells (all output vec4s) and reads the
/// `(block+2)^3` input neighbourhood once, so each loaded input vec4 feeds every output that sees it.
fn gen_conv_blocked(c: &ConvGen) -> String {
    let (ca, cb, co) = (c.ca, c.cb, c.co);
    let cin = 4 * (ca + cb);
    let [bx, by, bz] = c.block;
    let nout = (bx * by * bz) as usize;
    let mut s = String::new();
    let _ = writeln!(
        s,
        "{}const BNX: i32 = {}; const BNY: i32 = {};",
        consts(c.d),
        c.d[0] / 2,
        c.d[1] / 2
    );
    s.push_str(&wdecl(c.wn));
    if let Some(r) = c.fused {
        s.push_str(&gen_feat(r));
    } else {
        s.push_str("@group(0) @binding(1) var<storage, read> SA: array<vec4<f32>>;\n@group(0) @binding(2) var<storage, read> SB: array<vec4<f32>>;\n@group(0) @binding(3) var<storage, read_write> DST: array<vec4<f32>>;\n");
    }
    s.push_str("@compute @workgroup_size(8, 4, 4)\nfn main(@builtin(global_invocation_id) g: vec3<u32>) {\n");
    let _ = writeln!(
        s,
        "  let x0 = i32(g.x) * {bx}; let y0 = i32(g.y) * {by}; let z0 = i32(g.z) * {bz};"
    );
    s.push_str("  if (x0 >= NX || y0 >= NY || z0 >= NZ) { return; }\n");
    for o in 0..nout {
        for oc in 0..co {
            let _ = writeln!(s, "  var a{oc}_{o} = W[{}u];", c.b_off + oc);
        }
    }
    let (px, py, pz) = ((bx + 2) as usize, (by + 2) as usize, (bz + 2) as usize);
    let emit_src = |s: &mut String, name: &str, n4: usize, base_ch: usize, coarse: bool| {
        if n4 == 0 {
            return;
        }
        let _ = writeln!(s, "  for (var c4 = 0u; c4 < {n4}u; c4 = c4 + 1u) {{");
        let _ = writeln!(
            s,
            "    let wc = {}u + c4 * {}u;",
            c.w_off + base_ch * co,
            4 * co
        );
        for p in 0..px * py * pz {
            let (qx, qy, qz) = (p % px, (p / px) % py, p / (px * py));
            // outputs that see this input position
            let mut users = vec![];
            for oz in 0..bz as usize {
                for oy in 0..by as usize {
                    for ox in 0..bx as usize {
                        let (tx, ty, tz) = (
                            qx as i32 - ox as i32,
                            qy as i32 - oy as i32,
                            qz as i32 - oz as i32,
                        );
                        if (0..3).contains(&tx) && (0..3).contains(&ty) && (0..3).contains(&tz) {
                            users.push((
                                ox + bx as usize * (oy + by as usize * oz),
                                (tz * 9 + ty * 3 + tx) as usize,
                            ));
                        }
                    }
                }
            }
            if users.is_empty() {
                continue;
            }
            let _ = writeln!(
                s,
                "    {{ let xx = x0 + {} ; let yy = y0 + {}; let zz = z0 + {};",
                qx as i32 - 1,
                qy as i32 - 1,
                qz as i32 - 1
            );
            let _ = writeln!(
                s,
                "      let inb = xx >= 0 && yy >= 0 && zz >= 0 && xx < NX && yy < NY && zz < NZ;"
            );
            if coarse {
                let _ = writeln!(s, "      let ci = (u32(max(xx, 0) >> 1u) + u32(BNX) * (u32(max(yy, 0) >> 1u) + u32(BNY) * u32(max(zz, 0) >> 1u))) * {n4}u + c4;");
            } else {
                let _ = writeln!(s, "      let ci = u32(max(xx, 0) + NX * (max(yy, 0) + NY * max(zz, 0))) * {n4}u + c4;");
            }
            if c.fused.is_some() && name == "SA" {
                let _ = writeln!(s, "      let v = select(vec4<f32>(0.0), feat(xx, yy, zz, c4), inb && xx < RX && yy < RY && zz < RZ);");
            } else {
                let _ = writeln!(s, "      let v = select(vec4<f32>(0.0), {name}[ci], inb);");
            }
            for (o, tap) in users {
                for k in 0..4 {
                    for oc in 0..co {
                        let _ = writeln!(
                            s,
                            "      a{oc}_{o} = fma(W[wc + {}u], vec4<f32>(v.{}), a{oc}_{o});",
                            (tap * cin + k) * co + oc,
                            VEC[k]
                        );
                    }
                }
            }
            s.push_str("    }\n");
        }
        s.push_str("  }\n");
    };
    emit_src(&mut s, "SA", ca, 0, false);
    emit_src(&mut s, "SB", cb, ca * 4, true);
    for oz in 0..bz {
        for oy in 0..by {
            for ox in 0..bx {
                let o = (ox + bx * (oy + by * oz)) as usize;
                let _ = writeln!(
                    s,
                    "  {{ let x = x0 + {ox}; let y = y0 + {oy}; let z = z0 + {oz};"
                );
                let _ = writeln!(s, "    if (x < NX && y < NY && z < NZ) {{ let oi = u32(x + NX * (y + NY * z)) * {co}u;");
                for oc in 0..co {
                    if c.act {
                        let _ = writeln!(s, "      DST[oi + {oc}u] = select(a{oc}_{o}, a{oc}_{o} * {SLOPE:?}, a{oc}_{o} < vec4<f32>(0.0));");
                    } else {
                        let _ = writeln!(s, "      DST[oi + {oc}u] = a{oc}_{o};");
                    }
                }
                s.push_str("    } }\n");
            }
        }
    }
    s.push_str("}\n");
    s
}

fn gen_pool(fine: [u32; 3], c4: usize) -> String {
    let crs = [fine[0] / 2, fine[1] / 2, fine[2] / 2];
    format!(
        "{}const FX: i32 = {}; const FY: i32 = {};
@group(0) @binding(0) var<storage, read> src: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read_write> dst: array<vec4<f32>>;
@compute @workgroup_size(8, 4, 4)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {{
  let x = i32(g.x); let y = i32(g.y); let z = i32(g.z);
  if (x >= NX || y >= NY || z >= NZ) {{ return; }}
  for (var c = 0u; c < {c4}u; c = c + 1u) {{
    var s = vec4<f32>(0.0);
    for (var k = 0; k < 8; k = k + 1) {{
      let fx = 2 * x + (k & 1); let fy = 2 * y + ((k >> 1) & 1); let fz = 2 * z + (k >> 2);
      s = s + src[u32(fx + FX * (fy + FY * fz)) * {c4}u + c];
    }}
    dst[u32(x + NX * (y + NY * z)) * {c4}u + c] = s * 0.125;
  }}
}}
",
        consts(crs),
        fine[0],
        fine[1]
    )
}

fn gen_out(d: [u32; 3], pd: [u32; 3], c4: usize, w_off: usize, b_off: usize, wn: usize) -> String {
    let mut s = format!(
        "{}const PX: i32 = {}; const PY: i32 = {};
{}@group(0) @binding(1) var<storage, read> SA: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> lab: array<u32>;
@group(0) @binding(3) var<storage, read> mx: array<u32>;
@group(0) @binding(4) var<storage, read_write> q: array<f32>;
{NORM}
@compute @workgroup_size(8, 4, 4)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {{
  let x = i32(g.x); let y = i32(g.y); let z = i32(g.z);
  if (x >= NX || y >= NY || z >= NZ) {{ return; }}
  let i = u32(x + NX * (y + NY * z));
  if (lab[i] != 1u) {{ q[i] = 0.0; return; }}
  let ci = u32(x + PX * (y + PY * z)) * {c4}u;
  var a = W[{b_off}u].x;
",
        consts(d),
        pd[0],
        pd[1],
        wdecl(wn)
    );
    for c in 0..c4 {
        let _ = writeln!(s, "  a = a + dot(W[{}u], SA[ci + {c}u]);", w_off + c);
    }
    s.push_str("  // D = 0 everywhere: the exact answer is q = 0 (the network has biases and would return a constant field)\n  if (bitcast<f32>(mx[0]) <= 0.0) { q[i] = 0.0; return; }\n  q[i] = a * (sd_of() / bmax_of());\n}\n");
    s
}

impl GpuNet {
    pub fn from_bytes(gpu: &Arc<Gpu>, bytes: &[u8], dims: [u32; 3]) -> Result<GpuNet, String> {
        let net = Net::from_bytes(bytes)?;
        GpuNet::new(gpu, &net, dims).map_err(|e| format!("{e:?}"))
    }
    pub fn from_path(
        gpu: &Arc<Gpu>,
        path: &std::path::Path,
        dims: [u32; 3],
    ) -> Result<GpuNet, String> {
        GpuNet::new(gpu, &Net::load(path)?, dims).map_err(|e| format!("{e:?}"))
    }
    /// The embedded budget network (`weights/pressure.nfw`).
    pub fn embedded(gpu: &Arc<Gpu>, dims: [u32; 3]) -> GpuNet {
        GpuNet::from_bytes(gpu, EMBEDDED_BUDGET, dims).expect("embedded weights")
    }
    pub fn embedded_large(gpu: &Arc<Gpu>, dims: [u32; 3]) -> GpuNet {
        GpuNet::from_bytes(gpu, EMBEDDED_LARGE, dims).expect("embedded weights")
    }

    pub fn new(gpu: &Arc<Gpu>, net: &Net, dims: [u32; 3]) -> Result<GpuNet, NeuralError> {
        Self::with_variant(gpu, net, dims, Variant::current())
    }

    pub fn with_variant(
        gpu: &Arc<Gpu>,
        net: &Net,
        dims: [u32; 3],
        _v: Variant,
    ) -> Result<GpuNet, NeuralError> {
        let (tens_d, ops) = plan(net)?;
        let lv = net.cfg.levels();
        let m = 1u32 << (lv - 1);
        let pdims = dims.map(|d| d.div_ceil(m) * m);
        let (wv, offs, ranges) = pack_weights(net);
        let lw: Vec<Buffer> = ranges
            .iter()
            .enumerate()
            .map(|(i, &(a, b))| {
                let buf = gpu.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some(&format!("neural w{i}")),
                    size: ((b - a) * 16) as u64,
                    usage: wgpu::BufferUsages::UNIFORM
                        | wgpu::BufferUsages::STORAGE
                        | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                gpu.upload(&buf, &wv[a..b]);
                buf
            })
            .collect();
        let wn: Vec<usize> = ranges.iter().map(|&(a, b)| b - a).collect();
        let stats = gpu.storage("neural stats", 8);
        let tens: Vec<Buffer> = tens_d
            .iter()
            .enumerate()
            .map(|(i, t)| {
                let d = lvl(pdims, t.level);
                gpu.storage(
                    &format!("neural t{i}"),
                    (d[0] * d[1] * d[2]) as u64 * t.c4 as u64 * 16,
                )
            })
            .collect();
        let pipe = |name: &str, src: String| -> ComputePipeline {
            let module = gpu
                .device
                .create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: Some(name),
                    source: wgpu::ShaderSource::Wgsl(src.into()),
                });
            gpu.device
                .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some(name),
                    layout: None,
                    module: &module,
                    entry_point: Some("main"),
                    compilation_options: Default::default(),
                    cache: None,
                })
        };
        let first_co = net.layers[0].cout / 4;
        let fuse0 = block_for(pdims, first_co) != [1, 1, 1]
            && std::env::var("NF_FUSE").map(|v| v == "1").unwrap_or(false);
        let steps: Vec<Step> = step_sources(net, dims, pdims, &tens_d, &ops, &offs, &wn, fuse0)
            .into_iter()
            .map(|s| Step {
                pipe: pipe(&s.name, s.src),
                name: s.name,
                groups: s.groups,
                bufs: s.bufs,
                bind: None,
                flops: s.flops,
            })
            .collect();
        let macs_per_cell = nf_neural::net::macs_per_cell(&net.cfg);
        Ok(GpuNet {
            gpu: gpu.clone(),
            dims,
            pdims,
            lw,
            stats,
            tens,
            steps,
            bound: None,
            macs_per_cell,
            timer: None,
        })
    }

    pub fn dims(&self) -> [u32; 3] {
        self.dims
    }
    pub fn padded_dims(&self) -> [u32; 3] {
        self.pdims
    }
    pub fn step_names(&self) -> Vec<String> {
        self.steps.iter().map(|s| s.name.clone()).collect()
    }

    fn bind(&mut self, g: &MacBuffers) {
        if let Some((l, q, d)) = &self.bound {
            if *l == g.label && *q == g.q && *d == g.d {
                return;
            }
        }
        assert_eq!(g.dims, self.dims, "GpuNet built for other dimensions");
        for s in &mut self.steps {
            let slots: Vec<(u32, &Buffer)> = s
                .bufs
                .iter()
                .enumerate()
                .filter(|(_, b)| !matches!(b, B::Skip))
                .map(|(i, b)| {
                    (
                        i as u32,
                        match b {
                            B::Skip => unreachable!(),
                            B::Weights(i) => &self.lw[*i],
                            B::Stats => &self.stats,
                            B::Tens(i) => &self.tens[*i],
                            B::Label => &g.label,
                            B::Bx => &g.bx,
                            B::By => &g.by,
                            B::Bz => &g.bz,
                            B::D => &g.d,
                            B::Q => &g.q,
                        },
                    )
                })
                .collect();
            let entries: Vec<wgpu::BindGroupEntry> = slots
                .iter()
                .map(|(i, b)| wgpu::BindGroupEntry {
                    binding: *i,
                    resource: b.as_entire_binding(),
                })
                .collect();
            s.bind = Some(
                self.gpu
                    .device
                    .create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some(&s.name),
                        layout: &s.pipe.get_bind_group_layout(0),
                        entries: &entries,
                    }),
            );
        }
        self.bound = Some((g.label.clone(), g.q.clone(), g.d.clone()));
    }

    /// Per-step GPU times (ms) of one inference, in step order, with step names and FLOP counts. Needs
    /// `Gpu::timestamps`; the median of `reps` runs. Runs the network on the current contents of `g`.
    pub fn profile(&mut self, g: &MacBuffers, reps: usize) -> Vec<(String, f64, f64)> {
        self.bind(g);
        if self.timer.is_none() {
            self.timer = Some(GpuTimer::new(&self.gpu, self.steps.len() as u32 + 2));
        }
        let mut runs: Vec<Vec<f64>> = vec![];
        for _ in 0..reps {
            let mut timer = self.timer.take().unwrap();
            timer.reset();
            let mut enc = self.gpu.device.create_command_encoder(&Default::default());
            enc.clear_buffer(&self.stats, 0, None);
            timer.mark(&mut enc);
            for s in &self.steps {
                {
                    let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some(&s.name),
                        timestamp_writes: None,
                    });
                    pass.set_pipeline(&s.pipe);
                    pass.set_bind_group(0, s.bind.as_ref().unwrap(), &[]);
                    pass.dispatch_workgroups(s.groups[0], s.groups[1], s.groups[2]);
                }
                timer.mark(&mut enc);
            }
            timer.resolve(&mut enc);
            self.gpu.queue.submit([enc.finish()]);
            runs.push(timer.read(&self.gpu));
            self.timer = Some(timer);
        }
        let mut out = vec![];
        for (i, s) in self.steps.iter().enumerate() {
            let mut v: Vec<f64> = runs.iter().filter_map(|r| r.get(i).copied()).collect();
            v.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let ms = if std::env::var_os("NF_PROFILE_MEDIAN").is_some() {
                v.get(v.len() / 2).copied().unwrap_or(f64::NAN)
            } else {
                v.first().copied().unwrap_or(f64::NAN)
            };
            out.push((s.name.clone(), ms, s.flops));
        }
        out
    }
}

impl NeuralPass for GpuNet {
    fn encode(&mut self, enc: &mut CommandEncoder, g: &MacBuffers) {
        self.bind(g);
        enc.clear_buffer(&self.stats, 0, None);
        let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("neural"),
            timestamp_writes: None,
        });
        for s in &self.steps {
            pass.set_pipeline(&s.pipe);
            pass.set_bind_group(0, s.bind.as_ref().unwrap(), &[]);
            pass.dispatch_workgroups(s.groups[0], s.groups[1], s.groups[2]);
        }
    }
}

impl GpuNet {
    /// GPU time (ms) of the whole pass (one compute pass, as in the projection): (median, min, max) over `reps`
    /// runs measured with timestamp queries around the pass (needs `Gpu::timestamps`; NaN otherwise).
    pub fn time_total(&mut self, g: &MacBuffers, reps: usize) -> (f64, f64, f64) {
        let mut timer = GpuTimer::new(&self.gpu, 2);
        let mut v = vec![];
        for _ in 0..reps {
            timer.reset();
            let mut enc = self.gpu.device.create_command_encoder(&Default::default());
            timer.mark(&mut enc);
            self.encode(&mut enc, g);
            timer.mark(&mut enc);
            timer.resolve(&mut enc);
            self.gpu.queue.submit([enc.finish()]);
            if let Some(t) = timer.read(&self.gpu).first() {
                v.push(*t);
            }
        }
        if v.is_empty() {
            return (f64::NAN, f64::NAN, f64::NAN);
        }
        v.sort_by(|a, b| a.partial_cmp(b).unwrap());
        (v[v.len() / 2], v[0], v[v.len() - 1])
    }
}

/// Split the output vec4s over threads when the level has few cells (latency bound otherwise).
fn split_for(d: [u32; 3], co: usize) -> bool {
    let cells = d[0] * d[1] * d[2];
    let thr: u32 = std::env::var("NF_SPLIT_CELLS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(1 << 17);
    co > 1 && cells <= thr
}

/// Register blocking for the large (fine) levels: `NF_BLOCK_CELLS` = minimum cell count of the level (default 2^20),
/// `NF_BLOCK` = "x,y,z" block (default 2,2,2).
fn block_for(d: [u32; 3], co: usize) -> [u32; 3] {
    let cells = d[0] * d[1] * d[2];
    let thr: u32 = std::env::var("NF_BLOCK_CELLS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(1 << 18);
    let b: Vec<u32> = std::env::var("NF_BLOCK")
        .ok()
        .map(|v| v.split(',').filter_map(|x| x.parse().ok()).collect())
        .unwrap_or_else(|| vec![2, 2, 1]);
    if cells >= thr
        && b.len() == 3
        && d[0].is_multiple_of(b[0])
        && d[1].is_multiple_of(b[1])
        && d[2].is_multiple_of(b[2])
        && co * (b[0] * b[1] * b[2]) as usize <= 8
    {
        [b[0], b[1], b[2]]
    } else {
        [1, 1, 1]
    }
}

/// Bindings and the feature function of the fused input assembly (the 12 input channels of a cell as three vec4,
/// the same values as the `input` kernel writes: `D, q, b_xlo, b_xhi | b_ylo, b_yhi, b_zlo, b_zhi | air, fluid, 0, 0`).
fn gen_feat(r: [u32; 3]) -> String {
    format!(
        "const RX: i32 = {}; const RY: i32 = {}; const RZ: i32 = {};
@group(0) @binding(1) var<storage, read> lab: array<u32>;
@group(0) @binding(2) var<storage, read> bx: array<f32>;
@group(0) @binding(3) var<storage, read> by: array<f32>;
@group(0) @binding(4) var<storage, read> bz: array<f32>;
@group(0) @binding(5) var<storage, read> dd: array<f32>;
@group(0) @binding(6) var<storage, read> qp: array<f32>;
@group(0) @binding(7) var<storage, read> mx: array<u32>;
@group(0) @binding(8) var<storage, read_write> DST: array<vec4<f32>>;
fn sd_of() -> f32 {{ let v = bitcast<f32>(mx[0]); if (v > 0.0) {{ return v; }} return 1.0; }}
fn bmax_of() -> f32 {{ let v = bitcast<f32>(mx[1]); if (v > 0.0) {{ return v; }} return 1.0; }}
fn lv(i: i32) -> bool {{ return lab[u32(i)] == 1u; }}
fn feat(x: i32, y: i32, z: i32, c4: u32) -> vec4<f32> {{
  let i = x + RX * (y + RY * z);
  let l = lab[u32(i)];
  let fl = l == 1u;
  if (c4 == 2u) {{ return vec4<f32>(select(0.0, 1.0, l == 0u), select(0.0, 1.0, fl), 0.0, 0.0); }}
  let sd = sd_of(); let bm = bmax_of();
  let inv_b = 1.0 / bm;
  if (c4 == 0u) {{
    var dn = 0.0; var qn = 0.0;
    if (fl) {{ dn = dd[u32(i)] / sd; qn = qp[u32(i)] * (1.0 / (sd / bm)); }}
    let fx = x + (RX + 1) * (y + RY * z);
    var b0 = 0.0; var b1 = 0.0;
    var b = bx[u32(fx)];
    if (b > 0.0 && (fl || (x > 0 && lv(i - 1)))) {{ b0 = b * inv_b; }}
    b = bx[u32(fx + 1)];
    if (b > 0.0 && (fl || (x + 1 < RX && lv(i + 1)))) {{ b1 = b * inv_b; }}
    return vec4<f32>(dn, qn, b0, b1);
  }}
  let fy = x + RX * (y + (RY + 1) * z);
  var o = vec4<f32>(0.0);
  var b = by[u32(fy)];
  if (b > 0.0 && (fl || (y > 0 && lv(i - RX)))) {{ o.x = b * inv_b; }}
  b = by[u32(fy + RX)];
  if (b > 0.0 && (fl || (y + 1 < RY && lv(i + RX)))) {{ o.y = b * inv_b; }}
  b = bz[u32(i)];
  if (b > 0.0 && (fl || (z > 0 && lv(i - RX * RY)))) {{ o.z = b * inv_b; }}
  b = bz[u32(i + RX * RY)];
  if (b > 0.0 && (fl || (z + 1 < RZ && lv(i + RX * RY)))) {{ o.w = b * inv_b; }}
  return o;
}}
",
        r[0], r[1], r[2]
    )
}

#[cfg(test)]
mod shader_tests {
    use super::*;

    fn validate(name: &str, src: &str) {
        let module = naga::front::wgsl::parse_str(src)
            .unwrap_or_else(|e| panic!("{name}: {}", e.emit_to_string(src)));
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::default(),
        )
        .validate(&module)
        .unwrap_or_else(|e| panic!("{name}: {e:?}"));
    }

    /// Every kernel generated for both shipped networks: levels small enough to split per output, levels large
    /// enough to be register blocked, and the input assembly fused into the first layer or not.
    #[test]
    fn every_generated_kernel_validates() {
        for weights in [EMBEDDED_BUDGET, EMBEDDED_LARGE] {
            let net = Net::from_bytes(weights).expect("embedded weights");
            let (tens, ops) = plan(&net).expect("plan");
            let (_, offs, ranges) = pack_weights(&net);
            let wn: Vec<usize> = ranges.iter().map(|&(a, b)| b - a).collect();
            let m = 1u32 << (net.cfg.levels() - 1);
            for dims in [[16, 16, 16], [96, 48, 64]] {
                let pdims = dims.map(|d: u32| d.div_ceil(m) * m);
                let mut fuses = vec![false];
                if block_for(pdims, net.layers[0].cout / 4) != [1, 1, 1] {
                    fuses.push(true);
                }
                for fuse0 in fuses {
                    for step in step_sources(&net, dims, pdims, &tens, &ops, &offs, &wn, fuse0) {
                        validate(
                            &format!("{} at {dims:?}, fused {fuse0}", step.name),
                            &step.src,
                        );
                    }
                }
            }
        }
    }
}
