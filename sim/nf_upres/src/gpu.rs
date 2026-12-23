//! GPU inference: the same network as `Model::upscale`, in four kernels (prep, one conv per layer, finalize) plus a blend.
//!
//! ```ignore
//! let up = Upscaler::from_file(&gpu, "nf_upres/weights/up2.nfw")?;
//! let fine: wgpu::Buffer = up.upscale(&gpu, &coarse_density, [64, 64, 64]);   // f32 buffer, [z][y][x], 2x per axis
//! let mid = up.blend(&gpu, &fine_a, &fine_b, 0.3, fine_len);                  // temporal interpolation of two upscaled states
//! ```
use crate::model::*;
use nf_core::Gpu;
use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use wgpu::*;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct P {
    c: [u32; 4],
    d: [u32; 4],
    e: [u32; 2],
    f: [f32; 2],
}

struct Pipe {
    pipe: ComputePipeline,
}

/// `src` behind the parameter block every kernel of this module reads.
fn with_common(src: &str) -> String {
    format!("{}\n{}", include_str!("../shaders/common.wgsl"), src)
}

/// The convolution kernel's source for layers of at most `max_cin` input channels, `nv` output vec4s per thread.
fn conv_source(max_cin: usize, nv: usize) -> String {
    include_str!("../shaders/conv.wgsl").replace("MAXCIN_XN", &(max_cin * 27 * nv).to_string()).replace("NV", &format!("{nv}u"))
}

fn make_pipe(gpu: &Gpu, name: &str, src: &str) -> Pipe {
    let full = with_common(src);
    let module = gpu.device.create_shader_module(ShaderModuleDescriptor { label: Some(name), source: ShaderSource::Wgsl(full.into()) });
    let pipe = gpu.device.create_compute_pipeline(&ComputePipelineDescriptor {
        label: Some(name),
        layout: None,
        module: &module,
        entry_point: Some("main"),
        compilation_options: Default::default(),
        cache: None,
    });
    Pipe { pipe }
}

fn bind(gpu: &Gpu, pipe: &Pipe, bufs: &[&Buffer]) -> BindGroup {
    let bgl = pipe.pipe.get_bind_group_layout(0);
    let entries: Vec<BindGroupEntry> = bufs.iter().enumerate().map(|(i, b)| BindGroupEntry { binding: i as u32, resource: b.as_entire_binding() }).collect();
    gpu.device.create_bind_group(&BindGroupDescriptor { label: None, layout: &bgl, entries: &entries })
}

struct Scratch {
    /// input tensor `[in_ch][n]`
    input: Buffer,
    head: Buffer,
    /// per conv layer: (params, bind group)
    convs: Vec<(Buffer, BindGroup)>,
    prep_p: Buffer,
    fin_p: Buffer,
}

pub struct Upscaler {
    pub model: Model,
    prep: Pipe,
    conv: Pipe,
    fin: Pipe,
    blend: Pipe,
    weights: Buffer,
    /// 16-byte dummy bound where an optional input is absent
    dummy: Buffer,
    offsets: Vec<(u32, u32)>,
    scratch: Mutex<HashMap<[u32; 3], Arc<Scratch>>>,
}

/// vec4 output groups per thread in the conv kernel (2 = 8 outputs per thread, 4 = 16); `NF_UPRES_NV` overrides for experiments.
pub fn conv_nv() -> usize {
    std::env::var("NF_UPRES_NV").ok().and_then(|s| s.parse().ok()).unwrap_or(2)
}

fn params(c: [u32; 4], d: [u32; 4], e: [u32; 2], f: [f32; 2]) -> P {
    P { c, d, e, f }
}

impl Upscaler {
    pub fn new(gpu: &Gpu, model: &Model) -> Upscaler {
        assert!(model.cfg.r == 2 || model.cfg.r == 4, "r must be 2 or 4");
        assert!(model.cfg.layers().iter().all(|&(ci, _)| ci <= 32), "kernel supports at most 32 input channels per layer");
        let weights = gpu.storage("upres weights", (model.theta.len() * 4) as u64);
        gpu.upload(&weights, &model.theta);
        let mut offsets = vec![];
        let mut p = 0u32;
        for (ci, co) in model.cfg.layers() {
            offsets.push((p, p + (co * ci * 27) as u32));
            p += (co * ci * 27 + co) as u32;
        }
        Upscaler {
            model: model.clone(),
            prep: make_pipe(gpu, "upres_prep", include_str!("../shaders/prep.wgsl")),
            conv: make_pipe(gpu, "upres_conv", &conv_source(model.cfg.layers().iter().map(|l| l.0).max().unwrap(), conv_nv())),
            fin: make_pipe(gpu, "upres_final", include_str!("../shaders/finalize.wgsl")),
            blend: make_pipe(gpu, "upres_blend", include_str!("../shaders/blend.wgsl")),
            weights,
            dummy: gpu.storage("upres dummy", 16),
            offsets,
            scratch: Mutex::new(HashMap::new()),
        }
    }
    pub fn from_file(gpu: &Gpu, path: impl AsRef<std::path::Path>) -> Result<Upscaler, String> {
        Ok(Upscaler::new(gpu, &Model::load(path.as_ref())?))
    }
    pub fn scale(&self) -> u32 {
        self.model.cfg.r as u32
    }
    pub fn fine_dims(&self, dims: [u32; 3]) -> [u32; 3] {
        let r = self.scale();
        [dims[0] * r, dims[1] * r, dims[2] * r]
    }

    fn scratch(&self, gpu: &Gpu, dims: [u32; 3]) -> Arc<Scratch> {
        let mut m = self.scratch.lock().unwrap();
        if let Some(s) = m.get(&dims) {
            return s.clone();
        }
        let cfg = &self.model.cfg;
        let n = (dims[0] * dims[1] * dims[2]) as u64;
        let layers = cfg.layers();
        let input = gpu.storage("upres input", cfg.in_ch() as u64 * n * 4);
        let head = gpu.storage("upres head", (cfg.r * cfg.r * cfg.r) as u64 * n * 4);
        let maxh = cfg.hidden.iter().copied().max().unwrap_or(1) as u64;
        let ping = [gpu.storage("upres act a", maxh * n * 4), gpu.storage("upres act b", maxh * n * 4)];
        let mut convs = vec![];
        for (li, &(ci, co)) in layers.iter().enumerate() {
            let last = li + 1 == layers.len();
            let src: &Buffer = if li == 0 { &input } else { &ping[(li - 1) % 2] };
            let dst: &Buffer = if last { &head } else { &ping[li % 2] };
            let (wo, bo) = self.offsets[li];
            let pb = gpu.storage("upres conv params", 48);
            gpu.upload(&pb, &[params([dims[0], dims[1], dims[2], cfg.r as u32], [ci as u32, co as u32, wo, bo], [(!last) as u32, 0], [SLOPE, 0.0])]);
            let bg = bind(gpu, &self.conv, &[&pb, &self.weights, src, dst]);
            convs.push((pb, bg));
        }
        let prep_p = gpu.storage("upres prep params", 48);
        let fin_p = gpu.storage("upres fin params", 48);
        let s = Arc::new(Scratch { input, head, convs, prep_p, fin_p });
        m.insert(dims, s.clone());
        s
    }

    /// Record the upscale into `enc`. `out` must hold `fine_dims` f32. `solid_fine`: u32 per fine cell (1 = solid) or `None`;
    /// `vel`: coarse cell-centred velocity `[3][n]` f32 (required if the model was trained with velocity).
    pub fn encode(&self, gpu: &Gpu, enc: &mut CommandEncoder, coarse: &Buffer, dims: [u32; 3], solid_fine: Option<&Buffer>, vel: Option<&Buffer>, out: &Buffer) {
        self.encode_stages(gpu, enc, coarse, dims, solid_fine, vel, out, 7)
    }

    /// `stages` bit 0 = prep, bit 1 = convs, bit 2 = finalize (for timing the parts).
    pub fn encode_stages(&self, gpu: &Gpu, enc: &mut CommandEncoder, coarse: &Buffer, dims: [u32; 3], solid_fine: Option<&Buffer>, vel: Option<&Buffer>, out: &Buffer, stages: u32) {
        let cfg = &self.model.cfg;
        let s = self.scratch(gpu, dims);
        let mut flags = 0u32;
        if solid_fine.is_some() {
            flags |= 1;
        }
        if cfg.vel {
            assert!(vel.is_some(), "this model needs the coarse velocity");
            flags |= 2;
        }
        let pr = params([dims[0], dims[1], dims[2], cfg.r as u32], [0; 4], [0, flags], [VEL_SCALE, 0.0]);
        gpu.upload(&s.prep_p, &[pr]);
        gpu.upload(&s.fin_p, &[pr]);
        let dm = &self.dummy;
        let prep_bg = bind(gpu, &self.prep, &[&s.prep_p, coarse, solid_fine.unwrap_or(dm), vel.unwrap_or(dm), &s.input]);
        let fin_bg = bind(gpu, &self.fin, &[&s.fin_p, &s.input, &s.head, solid_fine.unwrap_or(dm), out]);
        let g = [(dims[0] + 3) / 4, (dims[1] + 3) / 4, (dims[2] + 3) / 4];
        let mut pass = enc.begin_compute_pass(&ComputePassDescriptor { label: Some("upres"), timestamp_writes: None });
        if stages & 1 != 0 {
            pass.set_pipeline(&self.prep.pipe);
            pass.set_bind_group(0, &prep_bg, &[]);
            pass.dispatch_workgroups(g[0], g[1], g[2]);
        }
        if stages & 2 != 0 {
            pass.set_pipeline(&self.conv.pipe);
            for (li, (_, bg)) in s.convs.iter().enumerate() {
                let co = cfg.layers()[li].1 as u32;
                pass.set_bind_group(0, bg, &[]);
                pass.dispatch_workgroups(g[0], g[1], g[2] * ((co + 4 * conv_nv() as u32 - 1) / (4 * conv_nv() as u32)));
            }
        }
        if stages & 4 != 0 {
            pass.set_pipeline(&self.fin.pipe);
            pass.set_bind_group(0, &fin_bg, &[]);
            pass.dispatch_workgroups(g[0], g[1], g[2]);
        }
    }

    /// GPU to GPU: coarse density buffer (`dims`, f32) to a new fine density buffer (`2x` or `4x` per axis).
    pub fn upscale(&self, gpu: &Gpu, coarse: &Buffer, dims: [u32; 3]) -> Buffer {
        let fd = self.fine_dims(dims);
        let out = gpu.storage("upres fine", (fd[0] * fd[1] * fd[2]) as u64 * 4);
        self.upscale_into(gpu, coarse, dims, None, None, &out);
        out
    }

    pub fn upscale_into(&self, gpu: &Gpu, coarse: &Buffer, dims: [u32; 3], solid_fine: Option<&Buffer>, vel: Option<&Buffer>, out: &Buffer) {
        let mut enc = gpu.device.create_command_encoder(&Default::default());
        self.encode(gpu, &mut enc, coarse, dims, solid_fine, vel, out);
        gpu.queue.submit([enc.finish()]);
    }

    /// Record `out = a + (b - a) * t` over `count` floats (temporal interpolation of two upscaled states).
    pub fn encode_blend(&self, gpu: &Gpu, enc: &mut CommandEncoder, a: &Buffer, b: &Buffer, t: f32, count: u32, out: &Buffer) {
        let pb = gpu.storage("upres blend params", 48);
        gpu.upload(&pb, &[params([count, 0, 0, 0], [0; 4], [0, 0], [t, 0.0])]);
        let bg = bind(gpu, &self.blend, &[&pb, a, b, out]);
        let groups = (count + 255) / 256;
        let (gx, gy) = if groups > 65535 { (65535, (groups + 65534) / 65535) } else { (groups, 1) };
        let mut pass = enc.begin_compute_pass(&ComputePassDescriptor { label: Some("upres blend"), timestamp_writes: None });
        pass.set_pipeline(&self.blend.pipe);
        pass.set_bind_group(0, &bg, &[]);
        pass.dispatch_workgroups(gx, gy, 1);
    }

    /// New buffer holding the blend of two upscaled states: `t = 0` is `a`, `t = 1` is `b`. Linear, so each coarse
    /// cell's mean is the same blend of the two means, and non-negativity is kept.
    pub fn blend(&self, gpu: &Gpu, a: &Buffer, b: &Buffer, t: f32, count: u32) -> Buffer {
        let out = gpu.storage("upres blended", count as u64 * 4);
        let mut enc = gpu.device.create_command_encoder(&Default::default());
        self.encode_blend(gpu, &mut enc, a, b, t, count, &out);
        gpu.queue.submit([enc.finish()]);
        out
    }
}

#[cfg(test)]
mod shader_tests {
    use super::*;

    fn validate(name: &str, src: &str) {
        let module = naga::front::wgsl::parse_str(src).unwrap_or_else(|e| panic!("{name}: {}", e.emit_to_string(src)));
        naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::default())
            .validate(&module)
            .unwrap_or_else(|e| panic!("{name}: {e:?}"));
    }

    /// Every kernel the upscaler and the nudge compile, the convolution at both supported widths.
    #[test]
    fn every_kernel_validates() {
        for (name, src) in [("prep", include_str!("../shaders/prep.wgsl")), ("finalize", include_str!("../shaders/finalize.wgsl")), ("blend", include_str!("../shaders/blend.wgsl"))] {
            validate(name, &with_common(src));
        }
        for nv in [2, 4] {
            for max_cin in [8, 32] {
                validate(&format!("conv nv {nv} cin {max_cin}"), &with_common(&conv_source(max_cin, nv)));
            }
        }
        validate("nudge", include_str!("../shaders/nudge.wgsl"));
    }
}
