//! Fully convolutional 3D U-Net with manual backprop, Adam, `.nfw` weights.
//!
//! Layout: every tensor is channel-major `[C][Z][Y][X]`, contiguous. Convolutions are 3x3x3 with zero
//! padding (the last layer is 1x1x1), LeakyReLU(0.01) after every conv but the last, average pooling
//! by 2 going down, nearest-neighbour upsampling (documented choice: no extra GPU kernel, the conv after
//! the concat smooths it) with skip concatenation going up.
use crate::case::{ui, vi, wi, Case, AIR, FLUID};
use crate::operator::Level;
use rayon::prelude::*;
use std::sync::OnceLock;

pub const SLOPE: f32 = 0.01;

// ---------------------------------------------------------------- kernels

pub mod kern {
    use super::*;

    #[inline(always)]
    pub fn axpy3(dst: &mut [f32], src: &[f32], w: [f32; 3]) {
        let n = dst.len();
        if n == 1 {
            dst[0] += w[1] * src[0];
            return;
        }
        dst[0] += w[1] * src[0] + w[2] * src[1];
        dst[n - 1] += w[0] * src[n - 2] + w[1] * src[n - 1];
        if n > 2 {
            let (a, b, c) = (&src[0..n - 2], &src[1..n - 1], &src[2..n]);
            for (((d, &a), &b), &c) in dst[1..n - 1].iter_mut().zip(a).zip(b).zip(c) {
                *d += w[0] * a + w[1] * b + w[2] * c;
            }
        }
    }

    /// `[sum g[x] s[x-1], sum g[x] s[x], sum g[x] s[x+1]]`
    #[inline(always)]
    pub fn dot3(g: &[f32], s: &[f32]) -> [f32; 3] {
        let n = g.len();
        let mut d1 = 0.0f32;
        for (&a, &b) in g.iter().zip(s) {
            d1 += a * b;
        }
        if n == 1 {
            return [0.0, d1, 0.0];
        }
        let mut d0 = 0.0f32;
        for (&a, &b) in g[1..].iter().zip(&s[..n - 1]) {
            d0 += a * b;
        }
        let mut d2 = 0.0f32;
        for (&a, &b) in g[..n - 1].iter().zip(&s[1..]) {
            d2 += a * b;
        }
        [d0, d1, d2]
    }

    #[inline(always)]
    fn fwd_plane_impl(
        out: &mut [f32],
        input: &[f32],
        w: &[f32],
        bias: f32,
        cin: usize,
        co: usize,
        z: usize,
        d: [usize; 3],
        act: bool,
    ) {
        let [nx, ny, nz] = d;
        let plane = nx * ny;
        out.fill(bias);
        for ci in 0..cin {
            let wb = (co * cin + ci) * 27;
            for kz in 0..3 {
                let zz = z as isize + kz as isize - 1;
                if zz < 0 || zz >= nz as isize {
                    continue;
                }
                let inp = &input[(ci * nz + zz as usize) * plane..][..plane];
                for ky in 0..3 {
                    let w3 = [
                        w[wb + (kz * 3 + ky) * 3],
                        w[wb + (kz * 3 + ky) * 3 + 1],
                        w[wb + (kz * 3 + ky) * 3 + 2],
                    ];
                    for y in 0..ny {
                        let yy = y as isize + ky as isize - 1;
                        if yy < 0 || yy >= ny as isize {
                            continue;
                        }
                        let yy = yy as usize;
                        axpy3(
                            &mut out[y * nx..(y + 1) * nx],
                            &inp[yy * nx..(yy + 1) * nx],
                            w3,
                        );
                    }
                }
            }
        }
        if act {
            for v in out.iter_mut() {
                if *v < 0.0 {
                    *v *= SLOPE;
                }
            }
        }
    }

    #[inline(always)]
    fn bwd_plane_impl(
        gin: &mut [f32],
        gout: &[f32],
        w: &[f32],
        cin: usize,
        cout: usize,
        ci: usize,
        z: usize,
        d: [usize; 3],
    ) {
        let [nx, ny, nz] = d;
        let plane = nx * ny;
        for co in 0..cout {
            let wb = (co * cin + ci) * 27;
            for kz in 0..3 {
                let zo = z as isize + 1 - kz as isize;
                if zo < 0 || zo >= nz as isize {
                    continue;
                }
                let g = &gout[(co * nz + zo as usize) * plane..][..plane];
                for ky in 0..3 {
                    let b = wb + (kz * 3 + ky) * 3;
                    let w3 = [w[b + 2], w[b + 1], w[b]];
                    for y in 0..ny {
                        let yo = y as isize + 1 - ky as isize;
                        if yo < 0 || yo >= ny as isize {
                            continue;
                        }
                        let yo = yo as usize;
                        axpy3(
                            &mut gin[y * nx..(y + 1) * nx],
                            &g[yo * nx..(yo + 1) * nx],
                            w3,
                        );
                    }
                }
            }
        }
    }

    #[inline(always)]
    fn wgrad_impl(gw: &mut [f32], gout: &[f32], input: &[f32], d: [usize; 3]) {
        // gout: this output channel [Z][Y][X]; input: this input channel [Z][Y][X]; gw: 27 taps.
        let [nx, ny, nz] = d;
        let plane = nx * ny;
        for kz in 0..3 {
            for ky in 0..3 {
                let mut acc = [0.0f32; 3];
                for z in 0..nz {
                    let zz = z as isize + kz as isize - 1;
                    if zz < 0 || zz >= nz as isize {
                        continue;
                    }
                    for y in 0..ny {
                        let yy = y as isize + ky as isize - 1;
                        if yy < 0 || yy >= ny as isize {
                            continue;
                        }
                        let g = &gout[z * plane + y * nx..][..nx];
                        let s = &input[zz as usize * plane + yy as usize * nx..][..nx];
                        let t = dot3(g, s);
                        acc[0] += t[0];
                        acc[1] += t[1];
                        acc[2] += t[2];
                    }
                }
                let b = (kz * 3 + ky) * 3;
                gw[b] += acc[0];
                gw[b + 1] += acc[1];
                gw[b + 2] += acc[2];
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn fwd_plane_avx(
        out: &mut [f32],
        input: &[f32],
        w: &[f32],
        bias: f32,
        cin: usize,
        co: usize,
        z: usize,
        d: [usize; 3],
        act: bool,
    ) {
        fwd_plane_impl(out, input, w, bias, cin, co, z, d, act)
    }
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn bwd_plane_avx(
        gin: &mut [f32],
        gout: &[f32],
        w: &[f32],
        cin: usize,
        cout: usize,
        ci: usize,
        z: usize,
        d: [usize; 3],
    ) {
        bwd_plane_impl(gin, gout, w, cin, cout, ci, z, d)
    }
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn wgrad_avx(gw: &mut [f32], gout: &[f32], input: &[f32], d: [usize; 3]) {
        wgrad_impl(gw, gout, input, d)
    }

    fn has_avx() -> bool {
        static F: OnceLock<bool> = OnceLock::new();
        *F.get_or_init(|| {
            #[cfg(target_arch = "x86_64")]
            {
                std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma")
            }
            #[cfg(not(target_arch = "x86_64"))]
            {
                false
            }
        })
    }

    fn fwd_plane(
        out: &mut [f32],
        input: &[f32],
        w: &[f32],
        bias: f32,
        cin: usize,
        co: usize,
        z: usize,
        d: [usize; 3],
        act: bool,
    ) {
        #[cfg(target_arch = "x86_64")]
        if has_avx() {
            // SAFETY: `has_avx` found the `avx2` and `fma` that the function is compiled for.
            return unsafe { fwd_plane_avx(out, input, w, bias, cin, co, z, d, act) };
        }
        fwd_plane_impl(out, input, w, bias, cin, co, z, d, act)
    }
    fn bwd_plane(
        gin: &mut [f32],
        gout: &[f32],
        w: &[f32],
        cin: usize,
        cout: usize,
        ci: usize,
        z: usize,
        d: [usize; 3],
    ) {
        #[cfg(target_arch = "x86_64")]
        if has_avx() {
            // SAFETY: `has_avx` found the `avx2` and `fma` that the function is compiled for.
            return unsafe { bwd_plane_avx(gin, gout, w, cin, cout, ci, z, d) };
        }
        bwd_plane_impl(gin, gout, w, cin, cout, ci, z, d)
    }
    fn wgrad(gw: &mut [f32], gout: &[f32], input: &[f32], d: [usize; 3]) {
        #[cfg(target_arch = "x86_64")]
        if has_avx() {
            // SAFETY: `has_avx` found the `avx2` and `fma` that the function is compiled for.
            return unsafe { wgrad_avx(gw, gout, input, d) };
        }
        wgrad_impl(gw, gout, input, d)
    }

    /// 3x3x3 conv (+ optional LeakyReLU). `w`: `[cout][cin][3][3][3]`.
    pub fn conv3_fwd(
        input: &[f32],
        cin: usize,
        out: &mut [f32],
        _cout: usize,
        d: [usize; 3],
        w: &[f32],
        b: &[f32],
        act: bool,
    ) {
        let [nx, ny, nz] = d;
        let plane = nx * ny;
        out.par_chunks_mut(plane).enumerate().for_each(|(idx, o)| {
            let (co, z) = (idx / nz, idx % nz);
            fwd_plane(o, input, w, b[co], cin, co, z, d, act);
        });
        let _ = ny;
    }

    /// Accumulates into `gin`, `gw`, `gb`. `gout` must already include the activation derivative.
    pub fn conv3_bwd(
        input: Option<&[f32]>,
        gin: Option<&mut [f32]>,
        gout: &[f32],
        cin: usize,
        cout: usize,
        d: [usize; 3],
        w: &[f32],
        gw: &mut [f32],
        gb: &mut [f32],
    ) {
        let [nx, ny, nz] = d;
        let plane = nx * ny;
        let n = plane * nz;
        if let Some(gin) = gin {
            gin.par_chunks_mut(plane).enumerate().for_each(|(idx, g)| {
                let (ci, z) = (idx / nz, idx % nz);
                bwd_plane(g, gout, w, cin, cout, ci, z, d);
            });
        }
        gb.par_iter_mut().enumerate().for_each(|(co, g)| {
            *g += gout[co * n..(co + 1) * n].iter().sum::<f32>();
        });
        if let Some(input) = input {
            gw.par_chunks_mut(27).enumerate().for_each(|(idx, g)| {
                let (co, ci) = (idx / cin, idx % cin);
                wgrad(
                    g,
                    &gout[co * n..(co + 1) * n],
                    &input[ci * n..(ci + 1) * n],
                    d,
                );
            });
        }
    }

    /// 2x2x2 stride-2 conv: `dout` = output (coarse) dims; input has dims `2*dout`. `w`: `[cout][cin][2][2][2]`.
    pub fn conv2s_fwd(
        input: &[f32],
        cin: usize,
        out: &mut [f32],
        dout: [usize; 3],
        w: &[f32],
        b: &[f32],
        act: bool,
    ) {
        let [mx, my, mz] = dout;
        let (nx, ny) = (2 * mx, 2 * my);
        let m = mx * my * mz;
        let n = nx * ny * 2 * mz;
        out.par_chunks_mut(m).enumerate().for_each(|(co, o)| {
            for z in 0..mz {
                for y in 0..my {
                    for x in 0..mx {
                        let mut s = b[co];
                        for ci in 0..cin {
                            let wb = (co * cin + ci) * 8;
                            let ib = ci * n;
                            for dz in 0..2 {
                                for dy in 0..2 {
                                    let row =
                                        ib + (2 * x) + nx * ((2 * y + dy) + ny * (2 * z + dz));
                                    s += w[wb + dz * 4 + dy * 2] * input[row]
                                        + w[wb + dz * 4 + dy * 2 + 1] * input[row + 1];
                                }
                            }
                        }
                        if act && s < 0.0 {
                            s *= SLOPE;
                        }
                        o[x + mx * (y + my * z)] = s;
                    }
                }
            }
        });
    }

    pub fn conv2s_bwd(
        input: &[f32],
        gin: Option<&mut [f32]>,
        gout: &[f32],
        cin: usize,
        cout: usize,
        dout: [usize; 3],
        w: &[f32],
        gw: &mut [f32],
        gb: &mut [f32],
    ) {
        let [mx, my, mz] = dout;
        let (nx, ny, nz) = (2 * mx, 2 * my, 2 * mz);
        let m = mx * my * mz;
        let n = nx * ny * nz;
        if let Some(gin) = gin {
            gin.par_chunks_mut(n).enumerate().for_each(|(ci, g)| {
                for z in 0..nz {
                    for y in 0..ny {
                        for x in 0..nx {
                            let tap = (z & 1) * 4 + (y & 1) * 2 + (x & 1);
                            let c = (x / 2) + mx * ((y / 2) + my * (z / 2));
                            let mut s = 0.0;
                            for co in 0..cout {
                                s += w[(co * cin + ci) * 8 + tap] * gout[co * m + c];
                            }
                            g[x + nx * (y + ny * z)] += s;
                        }
                    }
                }
            });
        }
        for co in 0..cout {
            gb[co] += gout[co * m..(co + 1) * m].iter().sum::<f32>();
        }
        gw.par_chunks_mut(8).enumerate().for_each(|(idx, g)| {
            let (co, ci) = (idx / cin, idx % cin);
            for z in 0..mz {
                for y in 0..my {
                    for x in 0..mx {
                        let go = gout[co * m + x + mx * (y + my * z)];
                        for dz in 0..2 {
                            for dy in 0..2 {
                                for dx in 0..2 {
                                    g[dz * 4 + dy * 2 + dx] += go
                                        * input[ci * n
                                            + (2 * x + dx)
                                            + nx * ((2 * y + dy) + ny * (2 * z + dz))];
                                }
                            }
                        }
                    }
                }
            }
        });
    }

    pub fn conv1_fwd(
        input: &[f32],
        cin: usize,
        out: &mut [f32],
        cout: usize,
        n: usize,
        w: &[f32],
        b: &[f32],
        act: bool,
    ) {
        out.par_chunks_mut(n).enumerate().for_each(|(co, o)| {
            o.fill(b[co]);
            for ci in 0..cin {
                let wv = w[co * cin + ci];
                for (d, &s) in o.iter_mut().zip(&input[ci * n..(ci + 1) * n]) {
                    *d += wv * s;
                }
            }
            if act {
                for v in o.iter_mut() {
                    if *v < 0.0 {
                        *v *= SLOPE;
                    }
                }
            }
        });
        let _ = cout;
    }

    pub fn conv1_bwd(
        input: Option<&[f32]>,
        gin: Option<&mut [f32]>,
        gout: &[f32],
        cin: usize,
        cout: usize,
        n: usize,
        w: &[f32],
        gw: &mut [f32],
        gb: &mut [f32],
    ) {
        if let Some(gin) = gin {
            gin.par_chunks_mut(n).enumerate().for_each(|(ci, g)| {
                for co in 0..cout {
                    let wv = w[co * cin + ci];
                    for (d, &s) in g.iter_mut().zip(&gout[co * n..(co + 1) * n]) {
                        *d += wv * s;
                    }
                }
            });
        }
        for co in 0..cout {
            gb[co] += gout[co * n..(co + 1) * n].iter().sum::<f32>();
        }
        if let Some(input) = input {
            for co in 0..cout {
                for ci in 0..cin {
                    let mut s = 0.0f32;
                    for (&a, &b) in gout[co * n..(co + 1) * n]
                        .iter()
                        .zip(&input[ci * n..(ci + 1) * n])
                    {
                        s += a * b;
                    }
                    gw[co * cin + ci] += s;
                }
            }
        }
    }
}

// ---------------------------------------------------------------- config / plan

#[derive(Clone, Debug, PartialEq)]
pub struct NetConfig {
    pub widths: Vec<usize>,
    /// Convs per encoder level (>= 1).
    pub enc_convs: Vec<usize>,
    /// Convs per decoder level (>= 1; the entry of the bottom level is unused).
    pub dec_convs: Vec<usize>,
    /// 10 per DESIGN.md, 11 with the optional residual channel `D - A q_prev`.
    pub in_ch: usize,
    /// 0 = nearest (the only implemented mode).
    pub up_mode: u32,
    /// Kernel size (1 or 3) of the convs at each level.
    pub ks: Vec<usize>,
    /// Replace average pooling by a learned 2x2x2 stride-2 conv (+LeakyReLU); it counts as the first
    /// encoder conv of its level.
    pub down_conv: bool,
    /// The net predicts a correction: `q_hat = q_prev + net` (input channel 1 is `q_prev`).
    pub delta: bool,
}

impl NetConfig {
    pub fn levels(&self) -> usize {
        self.widths.len()
    }
    /// The default budget config (see RESULTS.md for its MAC count).
    pub fn default_cfg() -> NetConfig {
        NetConfig::basic(vec![4, 8, 16, 24], vec![1; 4], vec![1; 4], 10)
    }
    /// 3x3x3 convs everywhere, average pooling, no delta output.
    pub fn basic(
        widths: Vec<usize>,
        enc_convs: Vec<usize>,
        dec_convs: Vec<usize>,
        in_ch: usize,
    ) -> NetConfig {
        let l = widths.len();
        NetConfig {
            widths,
            enc_convs,
            dec_convs,
            in_ch,
            up_mode: 0,
            ks: vec![3; l],
            down_conv: false,
            delta: false,
        }
    }
    fn legacy(&self) -> bool {
        !self.delta && !self.down_conv && self.ks.iter().all(|&k| k == 3)
    }
}

#[derive(Clone, Copy, Debug)]
pub struct LayerSpec {
    pub cin: usize,
    pub cout: usize,
    pub k: usize,
    pub w_off: usize,
    pub b_off: usize,
    /// Level (0 = full resolution) the layer runs at.
    pub level: usize,
}

#[derive(Clone, Copy, Debug)]
enum Op {
    Conv {
        l: usize,
        i: usize,
        o: usize,
        act: bool,
    },
    Pool {
        i: usize,
        o: usize,
    },
    Up {
        i: usize,
        o: usize,
    },
    Cat {
        a: usize,
        b: usize,
        o: usize,
    },
}

struct Plan {
    ops: Vec<Op>,
    /// (channels, level) of every tensor; tensor 0 is the input, the last is the output.
    tens: Vec<(usize, usize)>,
}

fn build(cfg: &NetConfig) -> (Vec<LayerSpec>, Plan) {
    let lv = cfg.levels();
    assert!(
        lv >= 1 && cfg.enc_convs.len() == lv && cfg.dec_convs.len() == lv && cfg.ks.len() == lv
    );
    assert!(cfg.enc_convs.iter().all(|&n| n >= 1) && cfg.ks.iter().all(|&k| k == 1 || k == 3));
    let mut layers: Vec<LayerSpec> = vec![];
    let mut ops = vec![];
    let mut tens = vec![(cfg.in_ch, 0usize)];
    let mut cur = 0usize;
    let mut skips = vec![];
    let mut off = 0usize;
    let mut add_conv = |layers: &mut Vec<LayerSpec>,
                        tens: &mut Vec<(usize, usize)>,
                        ops: &mut Vec<Op>,
                        cur: &mut usize,
                        cout: usize,
                        k: usize,
                        act: bool,
                        level: usize| {
        let cin = tens[*cur].0;
        let w_off = off;
        let b_off = w_off + cout * cin * k * k * k;
        off = b_off + cout;
        layers.push(LayerSpec {
            cin,
            cout,
            k,
            w_off,
            b_off,
            level,
        });
        tens.push((cout, level));
        let o = tens.len() - 1;
        ops.push(Op::Conv {
            l: layers.len() - 1,
            i: *cur,
            o,
            act,
        });
        *cur = o;
    };
    for l in 0..lv {
        let mut n_enc = cfg.enc_convs[l];
        if l > 0 {
            if cfg.down_conv {
                add_conv(
                    &mut layers,
                    &mut tens,
                    &mut ops,
                    &mut cur,
                    cfg.widths[l],
                    2,
                    true,
                    l,
                );
                n_enc -= 1;
            } else {
                tens.push((tens[cur].0, l));
                ops.push(Op::Pool {
                    i: cur,
                    o: tens.len() - 1,
                });
                cur = tens.len() - 1;
            }
        }
        for _ in 0..n_enc {
            add_conv(
                &mut layers,
                &mut tens,
                &mut ops,
                &mut cur,
                cfg.widths[l],
                cfg.ks[l],
                true,
                l,
            );
        }
        skips.push(cur);
    }
    for l in (0..lv.saturating_sub(1)).rev() {
        tens.push((tens[cur].0, l));
        ops.push(Op::Up {
            i: cur,
            o: tens.len() - 1,
        });
        let up = tens.len() - 1;
        tens.push((tens[skips[l]].0 + tens[up].0, l));
        ops.push(Op::Cat {
            a: skips[l],
            b: up,
            o: tens.len() - 1,
        });
        cur = tens.len() - 1;
        for _ in 0..cfg.dec_convs[l] {
            add_conv(
                &mut layers,
                &mut tens,
                &mut ops,
                &mut cur,
                cfg.widths[l],
                cfg.ks[l],
                true,
                l,
            );
        }
    }
    add_conv(&mut layers, &mut tens, &mut ops, &mut cur, 1, 1, false, 0);
    (layers, Plan { ops, tens })
}

/// Multiply-accumulates per full-resolution cell for one forward pass.
pub fn macs_per_cell(cfg: &NetConfig) -> f64 {
    let (layers, _) = build(cfg);
    layers
        .iter()
        .map(|l| (l.cin * l.cout * l.k * l.k * l.k) as f64 / 8f64.powi(l.level as i32))
        .sum()
}

pub fn param_count(cfg: &NetConfig) -> usize {
    let (layers, _) = build(cfg);
    layers
        .iter()
        .map(|l| l.cin * l.cout * l.k * l.k * l.k + l.cout)
        .sum()
}

// ---------------------------------------------------------------- net

#[derive(Clone)]
pub struct Net {
    pub cfg: NetConfig,
    pub layers: Vec<LayerSpec>,
    pub theta: Vec<f32>,
}

pub struct Cache {
    tens: Vec<Vec<f32>>,
    dims: [usize; 3],
}

fn lvl_dims(d: [usize; 3], l: usize) -> [usize; 3] {
    [d[0] >> l, d[1] >> l, d[2] >> l]
}

impl Net {
    /// He initialisation (fan-in, LeakyReLU gain), zero biases, zero last layer so `q_hat = 0` at start.
    pub fn new(cfg: NetConfig, seed: u64) -> Net {
        let (layers, _) = build(&cfg);
        let total = layers.iter().map(|l| l.b_off + l.cout).max().unwrap();
        let mut theta = vec![0.0f32; total];
        let mut rng = crate::rng::Rng::new(seed);
        for (i, l) in layers.iter().enumerate() {
            if i + 1 == layers.len() {
                continue;
            }
            let std = (2.0 / ((1.0 + (SLOPE * SLOPE) as f64) * (l.cin * l.k * l.k * l.k) as f64))
                .sqrt() as f32;
            for w in &mut theta[l.w_off..l.b_off] {
                *w = rng.normal() * std;
            }
        }
        Net { cfg, layers, theta }
    }

    pub fn param_count(&self) -> usize {
        self.theta.len()
    }

    /// Forward pass. `feats`: `[in_ch][n]`, `mask`: 1 on FLUID cells. Returns the cache (output = last tensor).
    pub fn forward_cache(&self, feats: &[f32], mask: &[f32], dims: [usize; 3]) -> Cache {
        assert!(
            dims.iter()
                .all(|&d| d % (1 << (self.cfg.levels() - 1)) == 0),
            "dims must be divisible by 2^(levels-1)"
        );
        let (_, plan) = build(&self.cfg);
        let n = dims[0] * dims[1] * dims[2];
        assert_eq!(feats.len(), self.cfg.in_ch * n);
        let mut tens: Vec<Vec<f32>> = plan
            .tens
            .iter()
            .map(|&(c, l)| {
                let d = lvl_dims(dims, l);
                vec![0.0f32; c * d[0] * d[1] * d[2]]
            })
            .collect();
        tens[0].copy_from_slice(feats);
        for op in &plan.ops {
            match *op {
                Op::Conv { l, i, o, act } => {
                    let ls = &self.layers[l];
                    let d = lvl_dims(dims, ls.level);
                    let (a, b) = tens.split_at_mut(o);
                    let w = &self.theta[ls.w_off..ls.b_off];
                    let bias = &self.theta[ls.b_off..ls.b_off + ls.cout];
                    if ls.k == 2 {
                        kern::conv2s_fwd(&a[i], ls.cin, &mut b[0], d, w, bias, act);
                    } else if ls.k == 3 {
                        kern::conv3_fwd(&a[i], ls.cin, &mut b[0], ls.cout, d, w, bias, act);
                    } else {
                        kern::conv1_fwd(
                            &a[i],
                            ls.cin,
                            &mut b[0],
                            ls.cout,
                            d[0] * d[1] * d[2],
                            w,
                            bias,
                            act,
                        );
                    }
                }
                Op::Pool { i, o } => {
                    let c = plan.tens[i].0;
                    let d = lvl_dims(dims, plan.tens[i].1);
                    let (a, b) = tens.split_at_mut(o);
                    pool_fwd(&a[i], c, d, &mut b[0]);
                }
                Op::Up { i, o } => {
                    let c = plan.tens[i].0;
                    let d = lvl_dims(dims, plan.tens[o].1);
                    let (a, b) = tens.split_at_mut(o);
                    up_fwd(&a[i], c, d, &mut b[0]);
                }
                Op::Cat { a, b, o } => {
                    let (x, y) = tens.split_at_mut(o);
                    let dst = &mut y[0];
                    let la = x[a].len();
                    dst[..la].copy_from_slice(&x[a]);
                    dst[la..].copy_from_slice(&x[b]);
                }
            }
        }
        let last = tens.len() - 1;
        for (v, &m) in tens[last].iter_mut().zip(mask) {
            *v *= m;
        }
        if self.cfg.delta {
            for i in 0..n {
                tens[last][i] += feats[n + i] * mask[i];
            }
        }
        Cache { tens, dims }
    }

    pub fn output<'a>(&self, c: &'a Cache) -> &'a [f32] {
        c.tens.last().unwrap()
    }

    /// Inference on normalised features.
    pub fn forward(&self, feats: &[f32], mask: &[f32], dims: [usize; 3]) -> Vec<f32> {
        let c = self.forward_cache(feats, mask, dims);
        c.tens.into_iter().last().unwrap()
    }

    /// Backprop: `gq` = dL/dq_hat (after masking). Accumulates into `grad` (same layout as `theta`).
    pub fn backward(&self, cache: &Cache, mask: &[f32], gq: &[f32], grad: &mut [f32]) {
        let (_, plan) = build(&self.cfg);
        let dims = cache.dims;
        let mut g: Vec<Vec<f32>> = plan
            .tens
            .iter()
            .map(|&(c, l)| {
                let d = lvl_dims(dims, l);
                vec![0.0f32; c * d[0] * d[1] * d[2]]
            })
            .collect();
        let last = g.len() - 1;
        for (i, v) in g[last].iter_mut().enumerate() {
            *v = gq[i] * mask[i];
        }
        for op in plan.ops.iter().rev() {
            match *op {
                Op::Conv { l, i, o, act } => {
                    let ls = &self.layers[l];
                    let d = lvl_dims(dims, ls.level);
                    let n = d[0] * d[1] * d[2];
                    let mut gout = std::mem::take(&mut g[o]);
                    if act {
                        for (gv, &ov) in gout.iter_mut().zip(&cache.tens[o]) {
                            if ov <= 0.0 {
                                *gv *= SLOPE;
                            }
                        }
                    }
                    let (gwb, rest) = grad.split_at_mut(ls.b_off);
                    let gw = &mut gwb[ls.w_off..];
                    let gb = &mut rest[..ls.cout];
                    let w = &self.theta[ls.w_off..ls.b_off];
                    let need_in = i != 0;
                    let gin = if need_in {
                        Some(g[i].as_mut_slice())
                    } else {
                        None
                    };
                    if ls.k == 2 {
                        kern::conv2s_bwd(&cache.tens[i], gin, &gout, ls.cin, ls.cout, d, w, gw, gb);
                    } else if ls.k == 3 {
                        kern::conv3_bwd(
                            Some(&cache.tens[i]),
                            gin,
                            &gout,
                            ls.cin,
                            ls.cout,
                            d,
                            w,
                            gw,
                            gb,
                        );
                    } else {
                        kern::conv1_bwd(
                            Some(&cache.tens[i]),
                            gin,
                            &gout,
                            ls.cin,
                            ls.cout,
                            n,
                            w,
                            gw,
                            gb,
                        );
                    }
                }
                Op::Pool { i, o } => {
                    let c = plan.tens[i].0;
                    let d = lvl_dims(dims, plan.tens[i].1);
                    let go = std::mem::take(&mut g[o]);
                    pool_bwd(&go, c, d, &mut g[i]);
                }
                Op::Up { i, o } => {
                    let c = plan.tens[i].0;
                    let d = lvl_dims(dims, plan.tens[o].1);
                    let go = std::mem::take(&mut g[o]);
                    up_bwd(&go, c, d, &mut g[i]);
                }
                Op::Cat { a, b, o } => {
                    let go = std::mem::take(&mut g[o]);
                    let la = g[a].len();
                    for (d, &s) in g[a].iter_mut().zip(&go[..la]) {
                        *d += s;
                    }
                    for (d, &s) in g[b].iter_mut().zip(&go[la..]) {
                        *d += s;
                    }
                }
            }
        }
    }

    // ------------------------------------------------------------ nfw
    /// `NFW1` (3x3x3 convs, avg-pool, absolute output) or `NFW2` (adds u32 flags: bit0 delta output, bit1 learned 2x2x2 down-convs, then u32 kernel size per level, after up_mode), u32 levels, widths[], enc_convs[], dec_convs[], u32 in_ch, u32 up_mode, then per layer
    /// (u32 cin, cout, k) followed by weights `[cout][cin][kz][ky][kx]` and biases, all f32 LE.
    pub fn to_bytes(&self) -> Vec<u8> {
        let v2 = !self.cfg.legacy();
        let mut b = if v2 {
            b"NFW2".to_vec()
        } else {
            b"NFW1".to_vec()
        };
        let mut put = |v: usize| b.extend_from_slice(&(v as u32).to_le_bytes());
        put(self.cfg.levels());
        for &w in &self.cfg.widths {
            put(w);
        }
        for &w in &self.cfg.enc_convs {
            put(w);
        }
        for &w in &self.cfg.dec_convs {
            put(w);
        }
        put(self.cfg.in_ch);
        put(self.cfg.up_mode as usize);
        if v2 {
            put(self.cfg.delta as usize | ((self.cfg.down_conv as usize) << 1));
            for &k in &self.cfg.ks {
                put(k);
            }
        }
        put(self.layers.len());
        for l in &self.layers {
            put(l.cin);
            put(l.cout);
            put(l.k);
        }
        for l in &self.layers {
            b.extend_from_slice(bytemuck::cast_slice(&self.theta[l.w_off..l.b_off]));
            b.extend_from_slice(bytemuck::cast_slice(&self.theta[l.b_off..l.b_off + l.cout]));
        }
        b
    }

    pub fn from_bytes(b: &[u8]) -> Result<Net, String> {
        if b.len() < 8 || (&b[0..4] != b"NFW1" && &b[0..4] != b"NFW2") {
            return Err("bad magic".into());
        }
        let mut pos = 4usize;
        let get = |pos: &mut usize| -> Result<usize, String> {
            let s = b.get(*pos..*pos + 4).ok_or("truncated")?;
            *pos += 4;
            Ok(u32::from_le_bytes(s.try_into().unwrap()) as usize)
        };
        let lv = get(&mut pos)?;
        let mut widths = vec![];
        let mut enc = vec![];
        let mut dec = vec![];
        for _ in 0..lv {
            widths.push(get(&mut pos)?);
        }
        for _ in 0..lv {
            enc.push(get(&mut pos)?);
        }
        for _ in 0..lv {
            dec.push(get(&mut pos)?);
        }
        let in_ch = get(&mut pos)?;
        let up_mode = get(&mut pos)? as u32;
        let mut cfg = NetConfig::basic(widths, enc, dec, in_ch);
        cfg.up_mode = up_mode;
        if &b[0..4] == b"NFW2" {
            let flags = get(&mut pos)?;
            cfg.delta = flags & 1 != 0;
            cfg.down_conv = flags & 2 != 0;
            cfg.ks = (0..lv)
                .map(|_| get(&mut pos))
                .collect::<Result<Vec<_>, _>>()?;
        }
        let (layers, _) = build(&cfg);
        if get(&mut pos)? != layers.len() {
            return Err("layer count mismatch".into());
        }
        for l in &layers {
            if (get(&mut pos)?, get(&mut pos)?, get(&mut pos)?) != (l.cin, l.cout, l.k) {
                return Err("layer shape mismatch".into());
            }
        }
        let total = layers.last().map(|l| l.b_off + l.cout).unwrap();
        let mut theta = vec![0.0f32; total];
        for l in &layers {
            for (off, len) in [(l.w_off, l.b_off - l.w_off), (l.b_off, l.cout)] {
                let bytes = b.get(pos..pos + 4 * len).ok_or("truncated weights")?;
                for (i, c) in bytes.chunks_exact(4).enumerate() {
                    theta[off + i] = f32::from_le_bytes(c.try_into().unwrap());
                }
                pos += 4 * len;
            }
        }
        Ok(Net { cfg, layers, theta })
    }

    // A real path from a headless tool, never a project file (Pulsar: architecture/std-fs-allowed.txt).
    #[expect(clippy::disallowed_methods)]
    pub fn save(&self, path: &std::path::Path) -> std::io::Result<()> {
        if let Some(p) = path.parent() {
            std::fs::create_dir_all(p)?;
        }
        std::fs::write(path, self.to_bytes())
    }

    // A real path from a headless tool, never a project file (Pulsar: architecture/std-fs-allowed.txt).
    #[expect(clippy::disallowed_methods)]
    pub fn load(path: &std::path::Path) -> Result<Net, String> {
        Net::from_bytes(&std::fs::read(path).map_err(|e| e.to_string())?)
    }
}

fn pool_fwd(input: &[f32], c: usize, d: [usize; 3], out: &mut [f32]) {
    let [nx, ny, nz] = d;
    let (mx, my, mz) = (nx / 2, ny / 2, nz / 2);
    let n = nx * ny * nz;
    let m = mx * my * mz;
    out.par_chunks_mut(m).enumerate().for_each(|(ch, o)| {
        let inp = &input[ch * n..(ch + 1) * n];
        for z in 0..mz {
            for y in 0..my {
                for x in 0..mx {
                    let mut s = 0.0;
                    for dz in 0..2 {
                        for dy in 0..2 {
                            for dx in 0..2 {
                                s += inp[(2 * x + dx) + nx * ((2 * y + dy) + ny * (2 * z + dz))];
                            }
                        }
                    }
                    o[x + mx * (y + my * z)] = s * 0.125;
                }
            }
        }
    });
    let _ = c;
}

fn pool_bwd(gout: &[f32], c: usize, d: [usize; 3], gin: &mut [f32]) {
    let [nx, ny, nz] = d;
    let (mx, my, mz) = (nx / 2, ny / 2, nz / 2);
    let n = nx * ny * nz;
    let m = mx * my * mz;
    gin.par_chunks_mut(n).enumerate().for_each(|(ch, g)| {
        let go = &gout[ch * m..(ch + 1) * m];
        for z in 0..nz {
            for y in 0..ny {
                for x in 0..nx {
                    g[x + nx * (y + ny * z)] += go[(x / 2) + mx * ((y / 2) + my * (z / 2))] * 0.125;
                }
            }
        }
    });
    let _ = (c, mz);
}

/// `input` has dims `lvl+1` = `d/2`... here `d` is the *input* (coarse) tensor's dims; output is `2d`.
fn up_fwd(input: &[f32], c: usize, dout: [usize; 3], out: &mut [f32]) {
    // `dout` is the dims of the OUTPUT (level l); the input lives at level l+1.
    let [nx, ny, nz] = dout;
    let (mx, my, mz) = (nx / 2, ny / 2, nz / 2);
    let n = nx * ny * nz;
    let m = mx * my * mz;
    out.par_chunks_mut(n).enumerate().for_each(|(ch, o)| {
        let inp = &input[ch * m..(ch + 1) * m];
        for z in 0..nz {
            for y in 0..ny {
                for x in 0..nx {
                    o[x + nx * (y + ny * z)] = inp[(x / 2) + mx * ((y / 2) + my * (z / 2))];
                }
            }
        }
    });
    let _ = c;
}

fn up_bwd(gout: &[f32], c: usize, dout: [usize; 3], gin: &mut [f32]) {
    let [nx, ny, nz] = dout;
    let (mx, my, mz) = (nx / 2, ny / 2, nz / 2);
    let n = nx * ny * nz;
    let m = mx * my * mz;
    gin.par_chunks_mut(m).enumerate().for_each(|(ch, g)| {
        let go = &gout[ch * n..(ch + 1) * n];
        for z in 0..nz {
            for y in 0..ny {
                for x in 0..nx {
                    g[(x / 2) + mx * ((y / 2) + my * (z / 2))] += go[x + nx * (y + ny * z)];
                }
            }
        }
    });
    let _ = (c, mz);
}

// ---------------------------------------------------------------- Adam

pub struct Adam {
    pub m: Vec<f32>,
    pub v: Vec<f32>,
    pub t: u32,
    pub b1: f32,
    pub b2: f32,
    pub eps: f32,
}

impl Adam {
    pub fn new(n: usize) -> Adam {
        Adam {
            m: vec![0.0; n],
            v: vec![0.0; n],
            t: 0,
            b1: 0.9,
            b2: 0.999,
            eps: 1e-8,
        }
    }
    pub fn step(&mut self, theta: &mut [f32], grad: &[f32], lr: f32) {
        self.t += 1;
        let c1 = 1.0 - self.b1.powi(self.t as i32);
        let c2 = 1.0 - self.b2.powi(self.t as i32);
        for i in 0..theta.len() {
            self.m[i] = self.b1 * self.m[i] + (1.0 - self.b1) * grad[i];
            self.v[i] = self.b2 * self.v[i] + (1.0 - self.b2) * grad[i] * grad[i];
            theta[i] -= lr * (self.m[i] / c1) / ((self.v[i] / c2).sqrt() + self.eps);
        }
    }
}

// ---------------------------------------------------------------- normalisation and features

#[derive(Clone, Copy, Debug)]
pub struct Norm {
    /// max |D| over fluid cells (1 if zero).
    pub sd: f32,
    /// max beta over live faces (1 if none).
    pub bmax: f32,
}

impl Norm {
    /// `q_phys = q_norm * sd / bmax`.
    pub fn q_scale(&self) -> f32 {
        self.sd / self.bmax
    }
}

#[inline]
fn live(b: f32, fluid_here: bool, other: Option<u32>) -> bool {
    b > 0.0 && (fluid_here || other == Some(FLUID))
}

/// Sanitised per-cell face coefficients `[xlo, xhi, ylo, yhi, zlo, zhi]`: a face counts only when it has a
/// positive coefficient and a FLUID cell on at least one side.
pub fn cell_betas(c: &Case, x: usize, y: usize, z: usize) -> [f32; 6] {
    let d = c.dims;
    let [nx, ny, nz] = d;
    let i = c.ci(x, y, z);
    let fl = c.label[i] == FLUID;
    let nb = |cond: bool, j: usize| if cond { Some(c.label[j]) } else { None };
    let faces = [
        (c.bx[ui(d, x, y, z)], nb(x > 0, i.wrapping_sub(1))),
        (c.bx[ui(d, x + 1, y, z)], nb(x + 1 < nx, i + 1)),
        (c.by[vi(d, x, y, z)], nb(y > 0, i.wrapping_sub(nx))),
        (c.by[vi(d, x, y + 1, z)], nb(y + 1 < ny, i + nx)),
        (c.bz[wi(d, x, y, z)], nb(z > 0, i.wrapping_sub(nx * ny))),
        (c.bz[wi(d, x, y, z + 1)], nb(z + 1 < nz, i + nx * ny)),
    ];
    let mut out = [0.0; 6];
    for (k, (b, o)) in faces.iter().enumerate() {
        if live(*b, fl, *o) {
            out[k] = *b;
        }
    }
    out
}

/// Normalise a case so the net sees `D / max|D|`, `beta / max(beta)`, `q * bmax / sd` (the operator
/// and `D` stay consistent: `A_n q_n = D_n`). Returns the normalised case (same labels).
pub fn normalize(c: &Case) -> (Case, Norm) {
    normalize_mode(c, false)
}

/// `delta`: the problem scale is `max|D - A q_prev|` (the correction problem `A dq = r`) instead of `max|D|`.
pub fn normalize_mode(c: &Case, delta: bool) -> (Case, Norm) {
    let [nx, ny, nz] = c.dims;
    let mut sd = 0.0f32;
    if delta {
        let l = Level::from_case(c);
        let mut r = vec![0.0; c.n()];
        l.residual(&c.q_prev, &c.d, &mut r);
        sd = r.iter().fold(0.0f32, |a, &b| a.max(b.abs()));
    } else {
        for i in 0..c.n() {
            if c.label[i] == FLUID {
                sd = sd.max(c.d[i].abs());
            }
        }
    }
    let mut bmax = 0.0f32;
    for z in 0..nz {
        for y in 0..ny {
            for x in 0..nx {
                for b in cell_betas(c, x, y, z) {
                    bmax = bmax.max(b);
                }
            }
        }
    }
    let norm = Norm {
        sd: if sd > 0.0 { sd } else { 1.0 },
        bmax: if bmax > 0.0 { bmax } else { 1.0 },
    };
    let mut o = c.clone();
    let inv_b = 1.0 / norm.bmax;
    for v in
        o.bx.iter_mut()
            .chain(o.by.iter_mut())
            .chain(o.bz.iter_mut())
    {
        *v *= inv_b;
    }
    let qs = 1.0 / norm.q_scale();
    for i in 0..o.n() {
        o.d[i] = c.d[i] / norm.sd;
        o.q_prev[i] = c.q_prev[i] * qs;
        o.q_ref[i] = c.q_ref[i] * qs;
    }
    (o, norm)
}

/// Input features `[in_ch][n]` of a normalised case: D, q_prev, six sanitised face betas, is_air,
/// is_fluid (and the residual `D - A q_prev` when `in_ch == 11`).
pub fn features(cn: &Case, in_ch: usize) -> Vec<f32> {
    let [nx, ny, nz] = cn.dims;
    let n = cn.n();
    let mut f = vec![0.0f32; in_ch * n];
    for z in 0..nz {
        for y in 0..ny {
            for x in 0..nx {
                let i = cn.ci(x, y, z);
                let lab = cn.label[i];
                if lab == FLUID {
                    f[i] = cn.d[i];
                    f[n + i] = cn.q_prev[i];
                    f[9 * n + i] = 1.0;
                }
                if lab == AIR {
                    f[8 * n + i] = 1.0;
                }
                let b = cell_betas(cn, x, y, z);
                for k in 0..6 {
                    f[(2 + k) * n + i] = b[k];
                }
            }
        }
    }
    if in_ch == 11 {
        let l = Level::from_case(cn);
        let mut r = vec![0.0; n];
        l.residual(&cn.q_prev, &cn.d, &mut r);
        f[10 * n..].copy_from_slice(&r);
    }
    f
}

pub fn fluid_mask(c: &Case) -> Vec<f32> {
    c.label.iter().map(|&l| (l == FLUID) as u8 as f32).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dataset::{generate, GenConfig};

    fn tiny() -> NetConfig {
        NetConfig::basic(vec![2, 3, 4, 4], vec![1; 4], vec![1; 4], 10)
    }

    #[test]
    fn shapes_and_zero_init() {
        let net = Net::new(NetConfig::default_cfg(), 1);
        let g = generate(
            1,
            &GenConfig {
                solve: false,
                ..GenConfig::train([16, 16, 16])
            },
        );
        let (cn, _) = normalize(&g.case);
        let f = features(&cn, 10);
        let q = net.forward(&f, &fluid_mask(&cn), cn.dims);
        assert_eq!(q.len(), 16 * 16 * 16);
        assert!(
            q.iter().all(|&v| v == 0.0),
            "last layer is zero-initialised"
        );
        assert!(net.param_count() == param_count(&net.cfg));
    }

    #[test]
    fn conv_matches_naive() {
        // 3x3x3 conv against a direct triple loop.
        let d = [6, 5, 4];
        let n = 6 * 5 * 4;
        let (cin, cout) = (3, 2);
        let mut rng = crate::rng::Rng::new(4);
        let inp: Vec<f32> = (0..cin * n).map(|_| rng.normal()).collect();
        let w: Vec<f32> = (0..cout * cin * 27).map(|_| rng.normal()).collect();
        let b = vec![0.3, -0.2];
        let mut out = vec![0.0; cout * n];
        kern::conv3_fwd(&inp, cin, &mut out, cout, d, &w, &b, false);
        let mut maxerr = 0.0f32;
        for co in 0..cout {
            for z in 0..d[2] {
                for y in 0..d[1] {
                    for x in 0..d[0] {
                        let mut s = b[co];
                        for ci in 0..cin {
                            for kz in 0..3 {
                                for ky in 0..3 {
                                    for kx in 0..3 {
                                        let (xx, yy, zz) = (
                                            x as isize + kx as isize - 1,
                                            y as isize + ky as isize - 1,
                                            z as isize + kz as isize - 1,
                                        );
                                        if xx < 0
                                            || yy < 0
                                            || zz < 0
                                            || xx >= d[0] as isize
                                            || yy >= d[1] as isize
                                            || zz >= d[2] as isize
                                        {
                                            continue;
                                        }
                                        s += w[((co * cin + ci) * 3 + kz) * 9 + ky * 3 + kx]
                                            * inp[ci * n
                                                + xx as usize
                                                + d[0] * (yy as usize + d[1] * zz as usize)];
                                    }
                                }
                            }
                        }
                        maxerr = maxerr.max((s - out[co * n + x + d[0] * (y + d[1] * z)]).abs());
                    }
                }
            }
        }
        assert!(maxerr < 1e-4, "conv mismatch {maxerr}");
    }

    #[test]
    fn gradient_check() {
        let cfg = tiny();
        let mut net = Net::new(cfg, 7);
        let mut rng = crate::rng::Rng::new(3);
        for v in net.theta.iter_mut() {
            if *v == 0.0 {
                *v = rng.normal() * 0.3; // un-zero the last layer and the biases
            }
        }
        for v in net.theta.iter_mut() {
            *v *= 0.3;
        }
        let last = net.layers.len() - 1;
        for (li, l) in net.layers.clone().iter().enumerate() {
            if li != last {
                for b in &mut net.theta[l.b_off..l.b_off + l.cout] {
                    *b = 0.5 + rng.f32(); // keep most units on the linear branch (kinks make FD meaningless)
                }
            }
        }
        let g = generate(
            2,
            &GenConfig {
                solve: false,
                ..GenConfig::train([8, 8, 8])
            },
        );
        let (cn, _) = normalize(&g.case);
        let feats = features(&cn, 10);
        let mask = fluid_mask(&cn);
        let wgt: Vec<f32> = (0..cn.n()).map(|_| rng.normal()).collect();
        let loss = |net: &Net| -> f64 {
            let q = net.forward(&feats, &mask, cn.dims);
            q.iter().zip(&wgt).map(|(&a, &b)| a as f64 * b as f64).sum()
        };
        let cache = net.forward_cache(&feats, &mask, cn.dims);
        let mut grad = vec![0.0f32; net.theta.len()];
        net.backward(&cache, &mask, &wgt, &mut grad);
        let gmax = grad.iter().fold(0.0f32, |a, &b| a.max(b.abs()));
        assert!(gmax > 1e-3);
        let (mut bad, mut checked, mut worst) = (0, 0, 0.0f64);
        for i in (0..net.theta.len()).step_by(5) {
            let h = 2e-3f32;
            let mut a = net.clone();
            a.theta[i] += h;
            let mut b = net.clone();
            b.theta[i] -= h;
            let fd = (loss(&a) - loss(&b)) / (2.0 * h as f64);
            let an = grad[i] as f64;
            let rel = (fd - an).abs() / fd.abs().max(an.abs()).max(1e-2 * gmax as f64);
            worst = worst.max(rel);
            checked += 1;
            if rel > 1e-2 {
                bad += 1;
                let ly = net
                    .layers
                    .iter()
                    .position(|l| i >= l.w_off && i < l.b_off + l.cout)
                    .unwrap();
                eprintln!("  param {i} layer {ly} fd {fd:.4e} an {an:.4e} rel {rel:.2e}");
            }
        }
        eprintln!("gradient check: {checked} params, {bad} above 1e-2, worst rel err {worst:.3e}");
        assert!(bad * 50 <= checked, "{bad}/{checked} params above 1e-2");
        assert!(worst < 5e-2, "worst {worst}");
    }

    #[test]
    fn nfw_round_trip() {
        let mut net = Net::new(NetConfig::default_cfg(), 5);
        let mut rng = crate::rng::Rng::new(1);
        for v in net.theta.iter_mut() {
            *v += rng.normal() * 0.01;
        }
        let b = net.to_bytes();
        let n2 = Net::from_bytes(&b).unwrap();
        assert_eq!(n2.cfg, net.cfg);
        assert_eq!(n2.theta, net.theta);
        assert!(Net::from_bytes(&b[..b.len() - 3]).is_err());
    }

    #[test]
    fn nfw2_round_trip_delta_downconv() {
        let mut cfg = NetConfig::basic(vec![4, 6, 8, 12], vec![1; 4], vec![1; 4], 11);
        cfg.delta = true;
        cfg.down_conv = true;
        cfg.ks = vec![1, 3, 3, 3];
        let mut net = Net::new(cfg, 9);
        let mut rng = crate::rng::Rng::new(2);
        for v in net.theta.iter_mut() {
            *v += rng.normal() * 0.01;
        }
        let b = net.to_bytes();
        assert_eq!(&b[0..4], b"NFW2");
        let n2 = Net::from_bytes(&b).unwrap();
        assert_eq!(n2.cfg, net.cfg);
        assert_eq!(n2.theta, net.theta);
        assert!(
            (macs_per_cell(&net.cfg) - 470.0).abs() < 1.0,
            "{}",
            macs_per_cell(&net.cfg)
        );
        // legacy configs still write NFW1
        assert_eq!(
            &Net::new(NetConfig::default_cfg(), 1).to_bytes()[0..4],
            b"NFW1"
        );
        // delta output with a zero last layer returns exactly the warm start
        let g = generate(3, &GenConfig::train([16, 16, 16]));
        let (cn, _) = normalize_mode(&g.case, true);
        let q = net_zero_last(&net).forward(&features(&cn, 11), &fluid_mask(&cn), cn.dims);
        for i in 0..cn.n() {
            assert!((q[i] - cn.q_prev[i] * fluid_mask(&cn)[i]).abs() < 1e-6);
        }
    }

    fn net_zero_last(n: &Net) -> Net {
        let mut m = n.clone();
        let l = *m.layers.last().unwrap();
        for v in &mut m.theta[l.w_off..l.b_off + l.cout] {
            *v = 0.0;
        }
        m
    }
    #[test]
    fn budget_numbers() {
        let cfg = NetConfig::default_cfg();
        let m = macs_per_cell(&cfg);
        eprintln!("default cfg: {} params, {m:.0} MAC/cell", param_count(&cfg));
        assert!(m > 1000.0 && m < 6000.0);
    }

    #[test]
    fn normalisation_is_consistent() {
        // A_n q_n = D_n holds for the normalised reference solution.
        let g = generate(8, &GenConfig::train([16, 16, 16]));
        let (cn, norm) = normalize(&g.case);
        let l = Level::from_case(&cn);
        let mut r = vec![0.0; cn.n()];
        l.residual(&cn.q_ref, &cn.d, &mut r);
        let nr = r.iter().map(|v| (*v as f64).powi(2)).sum::<f64>().sqrt();
        let nd = cn.d.iter().map(|v| (*v as f64).powi(2)).sum::<f64>().sqrt();
        assert!(nr < 1e-4 * nd.max(1e-9), "{nr} {nd}");
        assert!(norm.sd > 0.0 && norm.bmax > 0.0);
        let dmax = cn.d.iter().fold(0.0f32, |a, &b| a.max(b.abs()));
        assert!(dmax <= 1.0 + 1e-6);
    }
}
