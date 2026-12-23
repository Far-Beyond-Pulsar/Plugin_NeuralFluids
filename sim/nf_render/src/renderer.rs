use crate::mlp::MlpWeights;
use crate::*;
use nf_core::Gpu;
use std::sync::Arc;
use std::time::Instant;
use wgpu::*;

const MLP_WGSL: &str = include_str!("../shaders/mlp.wgsl");
const RENDER_WGSL: &str = include_str!("../shaders/render.wgsl");
const PREP_WGSL: &str = include_str!("../shaders/prep.wgsl");
const LIQUID_WGSL: &str = include_str!("../shaders/liquid.wgsl");
const MLP_TEST_WGSL: &str = include_str!("../shaders/mlp_test.wgsl");
const STRIDE: u32 = 65535 * 64;
const FRAME_STRIDE: u64 = 256;
const LEVELS: usize = 6;

#[derive(Clone, Copy, PartialEq)]
enum K {
    Uniform,
    UniformDyn,
    Ro,
    Rw,
}

fn make_bgl(device: &Device, kinds: &[K]) -> BindGroupLayout {
    let entries: Vec<BindGroupLayoutEntry> = kinds
        .iter()
        .enumerate()
        .map(|(i, k)| BindGroupLayoutEntry {
            binding: i as u32,
            visibility: ShaderStages::COMPUTE,
            ty: BindingType::Buffer {
                ty: match k {
                    K::Uniform | K::UniformDyn => BufferBindingType::Uniform,
                    K::Ro => BufferBindingType::Storage { read_only: true },
                    K::Rw => BufferBindingType::Storage { read_only: false },
                },
                has_dynamic_offset: *k == K::UniformDyn,
                min_binding_size: None,
            },
            count: None,
        })
        .collect();
    device.create_bind_group_layout(&BindGroupLayoutDescriptor { label: None, entries: &entries })
}

fn pipeline(device: &Device, src: &str, entry: &str, bgl: &BindGroupLayout) -> ComputePipeline {
    let module = device.create_shader_module(ShaderModuleDescriptor { label: Some(entry), source: ShaderSource::Wgsl(src.into()) });
    let layout = device.create_pipeline_layout(&PipelineLayoutDescriptor { label: None, bind_group_layouts: &[Some(bgl)], immediate_size: 0 });
    device.create_compute_pipeline(&ComputePipelineDescriptor {
        label: Some(entry),
        layout: Some(&layout),
        module: &module,
        entry_point: Some(entry),
        compilation_options: Default::default(),
        cache: None,
    })
}

fn ub(device: &Device, size: u64) -> Buffer {
    device.create_buffer(&BufferDescriptor { label: None, size: size.max(16), usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST, mapped_at_creation: false })
}

fn bind(b: &Buffer) -> BindingResource<'_> {
    b.as_entire_binding()
}

fn groups(n: u32) -> (u32, u32) {
    let g = n.div_ceil(64).max(1);
    if g <= 65535 {
        (g, 1)
    } else {
        (65535, g.div_ceil(65535))
    }
}

#[derive(Default)]
struct Pack(Vec<u32>);
impl Pack {
    fn f4(&mut self, v: [f32; 4]) {
        self.0.extend(v.iter().map(|x| x.to_bits()));
    }
    fn u4(&mut self, v: [u32; 4]) {
        self.0.extend(v);
    }
    fn v3(&mut self, v: [f32; 3], w: f32) {
        self.f4([v[0], v[1], v[2], w]);
    }
    fn bytes(&self) -> &[u8] {
        bytemuck::cast_slice(&self.0)
    }
}

fn norm3(v: [f32; 3]) -> [f32; 3] {
    let l = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt().max(1e-20);
    [v[0] / l, v[1] / l, v[2] / l]
}
fn cross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}
fn scale3(a: [f32; 3], s: f32) -> [f32; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}

struct VolRes {
    dims: [u32; 3],
    ext: Buffer,
    col: Buffer,
    peak: Buffer,
    offsets: [u32; 8],
}

struct LiqRes {
    dims: [u32; 3],
    field: Buffer,
    spec: Buffer,
    bricks: Buffer,
    acc: Buffer,
}

struct LiqState {
    enabled: bool,
    dims: [u32; 3],
    cell: f32,
    origin: [f32; 3],
    iso: f32,
    outside: f32,
}

pub struct Renderer {
    gpu: Arc<Gpu>,
    main_bgl: BindGroupLayout,
    main: ComputePipeline,
    resolve: ComputePipeline,
    prep_bgl: BindGroupLayout,
    prep: ComputePipeline,
    mip_bgl: BindGroupLayout,
    mip: ComputePipeline,
    liq_bgl: BindGroupLayout,
    liq_splat: ComputePipeline,
    liq_convert: ComputePipeline,
    liq_sdf: ComputePipeline,
    liq_bricks: ComputePipeline,
    liq_smooth: ComputePipeline,
    liq_smooth_back: ComputePipeline,
    /// Liquid surface reconstruction and shading options (the defaults reproduce the plain density iso-surface).
    pub look: crate::LiquidLook,
    /// Optional `vec4<f32>` per particle (same slots as the position buffer, xyz = velocity): feeds the speed
    /// channel that foam and spray shading read.
    pub liquid_velocity: Option<Buffer>,
    mlp_ub: Buffer,
    params_ub: Buffer,
    frame_ub: Buffer,
    frame_cap: u64,
    prep_ub: Buffer,
    mip_ubs: Vec<Buffer>,
    liq_ub: Buffer,
    dummy: Buffer,
    out: Option<([u32; 2], Buffer)>,
    vol: Option<VolRes>,
    liq: Option<LiqRes>,
    /// Milliseconds of the last render with `RenderOptions::measure` (GPU wait included).
    pub last_ms: f64,
    /// When set, `render_to_buffer` brackets the whole frame (prepare, march, resolve) with GPU timestamps and blocks
    /// until the frame is done (`last_gpu_ms`); needs `Gpu::timestamps`. For measurements only.
    pub gpu_timing: bool,
    /// GPU milliseconds of the last frame rendered with `gpu_timing` set.
    pub last_gpu_ms: f64,
    timer: Option<nf_core::GpuTimer>,
}

impl Renderer {
    pub fn new(gpu: &Arc<Gpu>) -> Self {
        Self::with_weights(gpu, &MlpWeights::shipped())
    }

    pub fn with_weights(gpu: &Arc<Gpu>, weights: &MlpWeights) -> Self {
        let d = &gpu.device;
        let main_src = format!("{MLP_WGSL}\n{RENDER_WGSL}");
        let main_bgl = make_bgl(d, &[K::Uniform, K::Uniform, K::UniformDyn, K::Ro, K::Ro, K::Ro, K::Ro, K::Ro, K::Ro, K::Rw]);
        let main = pipeline(d, &main_src, "cs_main", &main_bgl);
        let resolve = pipeline(d, &main_src, "cs_resolve", &main_bgl);
        let prep_bgl = make_bgl(d, &[K::Uniform, K::Ro, K::Ro, K::Rw, K::Rw, K::Rw]);
        let prep = pipeline(d, PREP_WGSL, "cs_prep", &prep_bgl);
        let mip_bgl = make_bgl(d, &[K::Uniform, K::Rw]);
        let mip = pipeline(d, PREP_WGSL, "cs_mip", &mip_bgl);
        let liq_bgl = make_bgl(d, &[K::Uniform, K::Ro, K::Rw, K::Rw, K::Rw, K::Rw, K::Ro]);
        let liq_splat = pipeline(d, LIQUID_WGSL, "cs_splat", &liq_bgl);
        let liq_convert = pipeline(d, LIQUID_WGSL, "cs_convert", &liq_bgl);
        let liq_sdf = pipeline(d, LIQUID_WGSL, "cs_sdf", &liq_bgl);
        let liq_bricks = pipeline(d, LIQUID_WGSL, "cs_bricks", &liq_bgl);
        let liq_smooth = pipeline(d, LIQUID_WGSL, "cs_smooth", &liq_bgl);
        let liq_smooth_back = pipeline(d, LIQUID_WGSL, "cs_smooth_back", &liq_bgl);
        let mlp_ub = ub(d, std::mem::size_of::<MlpWeights>() as u64);
        gpu.queue.write_buffer(&mlp_ub, 0, bytemuck::bytes_of(weights));
        Renderer {
            gpu: gpu.clone(),
            main_bgl,
            main,
            resolve,
            prep_bgl,
            prep,
            mip_bgl,
            mip,
            liq_bgl,
            liq_splat,
            liq_convert,
            liq_sdf,
            liq_bricks,
            liq_smooth,
            liq_smooth_back,
            look: Default::default(),
            liquid_velocity: None,
            mlp_ub,
            params_ub: ub(d, 4096),
            frame_ub: ub(d, FRAME_STRIDE * 8),
            frame_cap: 8,
            prep_ub: ub(d, 256),
            mip_ubs: (0..LEVELS).map(|_| ub(d, 64)).collect(),
            liq_ub: ub(d, 256),
            dummy: gpu.storage("nf_render dummy", 16),
            out: None,
            vol: None,
            liq: None,
            last_ms: 0.0,
            gpu_timing: false,
            last_gpu_ms: 0.0,
            timer: None,
        }
    }

    /// Render and read back linear HDR RGBA f32 (`width * height * 4` floats, row 0 at the top).
    pub fn render(&mut self, scene: &Scene, volume: Option<&VolumeSource>, liquid: Option<&LiquidSource>, opts: &RenderOptions) -> Vec<f32> {
        let n = (scene.camera.width * scene.camera.height * 4) as usize;
        let gpu = self.gpu.clone();
        let buf = self.render_to_buffer(scene, volume, liquid, opts);
        gpu.read::<f32>(buf, n)
    }

    /// Render into the renderer's own RGBA f32 buffer (resolved, averaged over the samples) and
    /// return it; it stays valid until the next render.
    pub fn render_to_buffer(&mut self, scene: &Scene, volume: Option<&VolumeSource>, liquid: Option<&LiquidSource>, opts: &RenderOptions) -> &Buffer {
        let gpu = self.gpu.clone();
        let d = &gpu.device;
        let (w, h) = (scene.camera.width, scene.camera.height);
        assert!(w > 0 && h > 0, "empty image");
        assert!(scene.colliders.len() <= MAX_COLLIDERS, "at most {MAX_COLLIDERS} colliders");
        let t_start = Instant::now();
        if self.out.as_ref().map(|o| o.0) != Some([w, h]) {
            self.out = Some(([w, h], gpu.storage("nf_render out", (w * h * 16) as u64)));
        }
        let samples = opts.samples.max(1);
        if samples as u64 > self.frame_cap {
            self.frame_cap = (samples as u64).next_power_of_two();
            self.frame_ub = ub(d, FRAME_STRIDE * self.frame_cap);
        }
        let mut frame = vec![0u8; (FRAME_STRIDE * samples as u64) as usize];
        for s in 0..samples {
            let (jx, jy) = if samples == 1 {
                (0.0f32, 0.0f32)
            } else {
                ((0.5 + s as f64 * 0.754_877_666_2).fract() as f32 - 0.5, (0.5 + s as f64 * 0.569_840_290_9).fract() as f32 - 0.5)
            };
            let mut p = Pack::default();
            p.f4([jx, jy, 0.0, 0.0]);
            p.u4([s, samples, 0, 0]);
            let o = (s as u64 * FRAME_STRIDE) as usize;
            frame[o..o + 32].copy_from_slice(p.bytes());
        }
        gpu.queue.write_buffer(&self.frame_ub, 0, &frame);

        let mut enc = d.create_command_encoder(&Default::default());
        let mut timer = if self.gpu_timing { Some(self.timer.take().unwrap_or_else(|| nf_core::GpuTimer::new(&gpu, 2))) } else { None };
        if let Some(t) = timer.as_mut() {
            t.reset();
            t.mark(&mut enc);
        }
        let mut vol_flags = 0u32;
        let mut vol_offsets = [0u32; 8];
        if let Some(v) = volume {
            vol_flags = 1 | if matches!(v.colour, VolumeColour::PerCell(_) | VolumeColour::Species { .. }) { 2 } else { 0 };
            vol_offsets = self.prepare_volume(&mut enc, v);
        }
        let mut liq = LiqState { enabled: false, dims: [1, 1, 1], cell: 1.0, origin: [0.0; 3], iso: 0.0, outside: 0.0 };
        if let Some(l) = liquid {
            liq = self.prepare_liquid(&mut enc, l);
        }

        let cam = &scene.camera;
        let fwd = norm3([cam.target[0] - cam.eye[0], cam.target[1] - cam.eye[1], cam.target[2] - cam.eye[2]]);
        let right = norm3(cross(fwd, cam.up));
        let up = cross(right, fwd);
        let th = (cam.fov_y * 0.5).tan();
        let aspect = w as f32 / h as f32;
        let sun_dir = norm3(scene.sun.dir);
        let mut p = Pack::default();
        p.v3(cam.eye, 0.0);
        p.v3(scale3(right, th * aspect), 0.0);
        p.v3(scale3(up, th), 0.0);
        p.v3(fwd, 0.0);
        p.u4([w, h, scene.colliders.len() as u32, opts.debug as u32]);
        p.v3(sun_dir, 0.0);
        p.v3(scale3(scene.sun.colour, scene.sun.intensity), scene.sun.disc);
        p.v3(scene.sky.zenith, 0.0);
        p.v3(scene.sky.horizon, 0.0);
        p.v3(scene.sky.ground, 0.0);
        match &scene.ground {
            Some(g) => {
                let (style, size, a, b) = match g.style {
                    GroundStyle::Checker { size, a, b } => (0.0, size, a, b),
                    GroundStyle::Flat(c) => (1.0, 1.0, c, c),
                    GroundStyle::Procedural { scale, a, b } => (2.0, scale, a, b),
                };
                p.f4([1.0, g.height, style, size]);
                p.v3(a, 0.0);
                p.v3(b, g.haze);
            }
            None => {
                p.f4([0.0, 0.0, 0.0, 1.0]);
                p.v3([0.0; 3], 0.0);
                p.v3([0.0; 3], 0.0);
            }
        }
        match scene.background {
            Some(b) => p.v3(b, 1.0),
            None => p.v3([0.0; 3], 0.0),
        }
        let (vo, vd, vdx) = match volume {
            Some(v) => (v.origin, v.dims, v.dx),
            None => ([0.0; 3], [1, 1, 1], 1.0),
        };
        p.v3(vo, vdx);
        p.u4([vd[0], vd[1], vd[2], vol_flags]);
        let vs = &opts.volume;
        p.f4([vs.anisotropy, vs.ms_strength, vs.ambient, 0.0]);
        let alb = match volume.map(|v| &v.colour) {
            Some(VolumeColour::Uniform(a)) => *a,
            _ => [0.9, 0.9, 0.9],
        };
        p.v3(alb, 0.0);
        p.u4([vs.max_steps.clamp(8, 1024), vs.ms_interval.max(1), vs.network as u32, vs.self_shadow_steps.min(64)]);
        p.f4([vs.step_cells.max(0.05), 0.0, 0.0, 0.0]);
        p.u4([vol_offsets[0], vol_offsets[1], vol_offsets[2], vol_offsets[3]]);
        p.u4([vol_offsets[4], vol_offsets[5], vol_offsets[6], vol_offsets[7]]);
        let (lior, lsdf) = match liquid {
            Some(l) => (l.ior, matches!(l.field, LiquidField::Sdf { .. })),
            None => (1.33, false),
        };
        p.v3(liq.origin, liq.cell);
        p.u4([liq.dims[0], liq.dims[1], liq.dims[2], liq.enabled as u32 | if lsdf { 2 } else { 0 }]);
        p.f4([liq.iso, lior, self.look.foam_speed, liq.outside]);
        p.f4([opts.liquid_shadow, self.look.foam, self.look.caustics, self.look.glint]);
        let species = liquid.map(|l| l.species).unwrap_or([LiquidSpecies::water(); 4]);
        for s in &species {
            p.v3(s.absorption, 0.0);
        }
        for s in &species {
            p.v3(s.scatter, 0.0);
        }
        for i in 0..MAX_COLLIDERS {
            match scene.colliders.get(i) {
                Some(c) => {
                    let (a, b) = match c.shape {
                        Shape::Sphere { centre, radius } => ([centre[0], centre[1], centre[2], 0.0], [radius, 0.0, 0.0, 0.0]),
                        Shape::Box { centre, half } => ([centre[0], centre[1], centre[2], 1.0], [half[0], half[1], half[2], 0.0]),
                        Shape::Capsule { a, b, radius } => ([a[0], a[1], a[2], 2.0], [b[0], b[1], b[2], radius]),
                    };
                    p.f4(a);
                    p.f4(b);
                    p.v3(c.colour, c.reflectivity.clamp(0.0, 1.0));
                }
                None => {
                    p.f4([0.0; 4]);
                    p.f4([0.0; 4]);
                    p.f4([0.0; 4]);
                }
            }
        }
        assert!(p.bytes().len() <= 4096);
        gpu.queue.write_buffer(&self.params_ub, 0, p.bytes());

        let (ext, col, peak) = match &self.vol {
            Some(v) if volume.is_some() => (&v.ext, &v.col, &v.peak),
            _ => (&self.dummy, &self.dummy, &self.dummy),
        };
        let (lf, ls, lb) = match &self.liq {
            Some(l) if liquid.is_some() => (&l.field, &l.spec, &l.bricks),
            _ => (&self.dummy, &self.dummy, &self.dummy),
        };
        let out = &self.out.as_ref().unwrap().1;
        let bg = d.create_bind_group(&BindGroupDescriptor {
            label: None,
            layout: &self.main_bgl,
            entries: &[
                BindGroupEntry { binding: 0, resource: bind(&self.params_ub) },
                BindGroupEntry { binding: 1, resource: bind(&self.mlp_ub) },
                BindGroupEntry { binding: 2, resource: BindingResource::Buffer(BufferBinding { buffer: &self.frame_ub, offset: 0, size: BufferSize::new(32) }) },
                BindGroupEntry { binding: 3, resource: bind(ext) },
                BindGroupEntry { binding: 4, resource: bind(col) },
                BindGroupEntry { binding: 5, resource: bind(peak) },
                BindGroupEntry { binding: 6, resource: bind(lf) },
                BindGroupEntry { binding: 7, resource: bind(ls) },
                BindGroupEntry { binding: 8, resource: bind(lb) },
                BindGroupEntry { binding: 9, resource: bind(out) },
            ],
        });
        let (gx, gy) = (w.div_ceil(8), h.div_ceil(8));
        for s in 0..samples {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&self.main);
            pass.set_bind_group(0, &bg, &[(s as u64 * FRAME_STRIDE) as u32]);
            pass.dispatch_workgroups(gx, gy, 1);
        }
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&self.resolve);
            pass.set_bind_group(0, &bg, &[0]);
            pass.dispatch_workgroups(gx, gy, 1);
        }
        if let Some(t) = timer.as_mut() {
            t.mark(&mut enc);
            t.resolve(&mut enc);
        }
        gpu.queue.submit([enc.finish()]);
        if let Some(t) = timer.take() {
            self.last_gpu_ms = t.read(&gpu).first().copied().unwrap_or(0.0);
            self.timer = Some(t);
        }
        if opts.measure {
            gpu.sync();
            self.last_ms = t_start.elapsed().as_secs_f64() * 1000.0;
        }
        &self.out.as_ref().unwrap().1
    }

    /// Copy the inputs into the renderer's grid, build the mip pyramid and the peak.
    fn prepare_volume(&mut self, enc: &mut CommandEncoder, v: &VolumeSource) -> [u32; 8] {
        let gpu = self.gpu.clone();
        let dims = v.dims;
        assert!(dims.iter().all(|&x| x > 0));
        if self.vol.as_ref().map(|r| r.dims) != Some(dims) {
            let mut offsets = [0u32; 8];
            let mut total = 0u64;
            for l in 0..LEVELS {
                offsets[l] = total as u32;
                let ld = level_dims(dims, l as u32);
                total += ld[0] as u64 * ld[1] as u64 * ld[2] as u64;
            }
            let cells = dims[0] as u64 * dims[1] as u64 * dims[2] as u64;
            self.vol = Some(VolRes {
                dims,
                ext: gpu.storage("nf_render ext pyramid", total * 4),
                col: gpu.storage("nf_render colour", cells * 16),
                peak: gpu.storage("nf_render peak", 16),
                offsets,
            });
        }
        let r = self.vol.as_ref().unwrap();
        let cells = dims[0] * dims[1] * dims[2];
        let (colour_mode, src_col) = match &v.colour {
            VolumeColour::Uniform(_) => (0u32, &self.dummy),
            VolumeColour::PerCell(b) => (1, *b),
            VolumeColour::Species { fractions, .. } => (2, *fractions),
        };
        let src_ext = v.extinction.unwrap_or(&self.dummy);
        if colour_mode != 2 {
            assert!(v.extinction.is_some(), "extinction buffer required unless colour is Species");
        }
        let mut p = Pack::default();
        p.u4([dims[0], dims[1], dims[2], STRIDE]);
        p.u4([v.extinction.is_some() as u32, colour_mode, 0, 0]);
        p.f4([v.extinction_scale, 0.0, 0.0, 0.0]);
        for k in 0..4 {
            match &v.colour {
                VolumeColour::Species { species, .. } => {
                    p.f4([species[k].extinction, 0.0, 0.0, 0.0]);
                    p.v3(species[k].albedo, 0.0);
                }
                _ => {
                    p.f4([0.0; 4]);
                    p.f4([0.0; 4]);
                }
            }
        }
        gpu.queue.write_buffer(&self.prep_ub, 0, p.bytes());
        gpu.queue.write_buffer(&r.peak, 0, &[0u8; 16]);
        let d = &gpu.device;
        let bg = d.create_bind_group(&BindGroupDescriptor {
            label: None,
            layout: &self.prep_bgl,
            entries: &[
                BindGroupEntry { binding: 0, resource: bind(&self.prep_ub) },
                BindGroupEntry { binding: 1, resource: bind(src_ext) },
                BindGroupEntry { binding: 2, resource: bind(src_col) },
                BindGroupEntry { binding: 3, resource: bind(&r.ext) },
                BindGroupEntry { binding: 4, resource: bind(&r.col) },
                BindGroupEntry { binding: 5, resource: bind(&r.peak) },
            ],
        });
        {
            let (gx, gy) = groups(cells);
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&self.prep);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(gx, gy, 1);
        }
        for l in 1..LEVELS {
            let sd = level_dims(dims, l as u32 - 1);
            let dd = level_dims(dims, l as u32);
            let mut p = Pack::default();
            p.u4([sd[0], sd[1], sd[2], r.offsets[l - 1]]);
            p.u4([dd[0], dd[1], dd[2], r.offsets[l]]);
            p.u4([STRIDE, 0, 0, 0]);
            gpu.queue.write_buffer(&self.mip_ubs[l], 0, p.bytes());
            let bg = d.create_bind_group(&BindGroupDescriptor {
                label: None,
                layout: &self.mip_bgl,
                entries: &[BindGroupEntry { binding: 0, resource: bind(&self.mip_ubs[l]) }, BindGroupEntry { binding: 1, resource: bind(&r.ext) }],
            });
            let (gx, gy) = groups(dd[0] * dd[1] * dd[2]);
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&self.mip);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(gx, gy, 1);
        }
        r.offsets
    }

    /// Splat particles (or copy the SDF) and build the brick maxima.
    fn prepare_liquid(&mut self, enc: &mut CommandEncoder, l: &LiquidSource) -> LiqState {
        let gpu = self.gpu.clone();
        let mut r0 = 0.0f32;
        let (dims, h, origin, count, rest_inv, kern_r, particles, sdf, iso_f, outside) = match &l.field {
            LiquidField::Particles { buffer, count, spacing } => {
                let mut h = l.cell.unwrap_or(spacing * 0.5);
                let size = [l.box_max[0] - l.box_min[0], l.box_max[1] - l.box_min[1], l.box_max[2] - l.box_min[2]];
                let maxd = size.iter().cloned().fold(0.0f32, f32::max);
                h = h.max(maxd / self.look.max_cells_axis.max(32) as f32);
                let dims = [0, 1, 2].map(|i| ((size[i] / h).ceil() as u32).max(1));
                let radius = l.kernel.unwrap_or(1.6) * spacing;
                r0 = self.look.mean_position_r0 * spacing;
                (dims, h, l.box_min, *count, 1.0 / lattice_rest_density(*spacing, radius), radius, Some(*buffer), None, l.iso, 0.0)
            }
            LiquidField::Sdf { buffer, dims, origin, dx } => (*dims, *dx, *origin, 0, 1.0, 0.0, None, Some(*buffer), -l.iso, -1.0e3),
        };
        let cells = dims[0] as u64 * dims[1] as u64 * dims[2] as u64;
        let bd = dims.map(|x| x.div_ceil(4));
        let nb = bd[0] as u64 * bd[1] as u64 * bd[2] as u64;
        if self.liq.as_ref().map(|r| r.dims) != Some(dims) {
            self.liq = Some(LiqRes {
                dims,
                field: gpu.storage("nf_render liquid field", cells * 12),
                spec: gpu.storage("nf_render liquid species", cells * 16),
                bricks: gpu.storage("nf_render liquid bricks", nb * 4),
                acc: gpu.storage("nf_render liquid acc", cells * 36),
            });
        }
        let r = self.liq.as_ref().unwrap();
        let mut p = Pack::default();
        p.v3(origin, h);
        p.u4([dims[0], dims[1], dims[2], count]);
        p.f4([kern_r, rest_inv, 4096.0, r0]);
        p.u4([bd[0], bd[1], bd[2], STRIDE]);
        let vel = self.liquid_velocity.clone().filter(|_| particles.is_some());
        p.f4([vel.is_some() as u32 as f32, self.look.blur, if particles.is_some() { self.look.mirror_walls as f32 } else { 0.0 }, 0.0]);
        p.v3(l.box_max, 0.0);
        gpu.queue.write_buffer(&self.liq_ub, 0, p.bytes());
        let d = &gpu.device;
        let bg = d.create_bind_group(&BindGroupDescriptor {
            label: None,
            layout: &self.liq_bgl,
            entries: &[
                BindGroupEntry { binding: 0, resource: bind(&self.liq_ub) },
                BindGroupEntry { binding: 1, resource: bind(particles.unwrap_or(&self.dummy)) },
                BindGroupEntry { binding: 2, resource: bind(&r.acc) },
                BindGroupEntry { binding: 3, resource: bind(&r.field) },
                BindGroupEntry { binding: 4, resource: bind(&r.spec) },
                BindGroupEntry { binding: 5, resource: bind(&r.bricks) },
                BindGroupEntry { binding: 6, resource: bind(sdf.or(vel.as_ref()).unwrap_or(&self.dummy)) },
            ],
        });
        let run = |enc: &mut CommandEncoder, pl: &ComputePipeline, n: u32| {
            let (gx, gy) = groups(n);
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(pl);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(gx, gy, 1);
        };
        if particles.is_some() {
            enc.clear_buffer(&r.acc, 0, None);
            run(enc, &self.liq_splat, count);
            run(enc, &self.liq_convert, cells as u32);
            if r0 > 0.0 {
                for _ in 0..self.look.blur_passes {
                    run(enc, &self.liq_smooth, cells as u32);
                    run(enc, &self.liq_smooth_back, cells as u32);
                }
            }
        } else {
            run(enc, &self.liq_sdf, cells as u32);
        }
        run(enc, &self.liq_bricks, nb as u32);
        LiqState { enabled: true, dims, cell: h, origin, iso: if r0 > 0.0 { 0.0 } else { iso_f }, outside: if r0 > 0.0 { -kern_r } else { outside } }
    }
}

fn level_dims(d: [u32; 3], l: u32) -> [u32; 3] {
    [(d[0] >> l).max(1), (d[1] >> l).max(1), (d[2] >> l).max(1)]
}

/// Sum of the poly6 kernel over a cubic lattice of the given spacing seen from a lattice point:
/// the field value of fully packed liquid, used to normalise the field to 1 at rest.
pub(crate) fn lattice_rest_density(spacing: f32, radius: f32) -> f32 {
    let n = (radius / spacing).ceil() as i32;
    let mut sum = 0.0f64;
    for z in -n..=n {
        for y in -n..=n {
            for x in -n..=n {
                let d2 = ((x * x + y * y + z * z) as f64) * (spacing as f64).powi(2);
                let q = d2 / (radius as f64).powi(2);
                if q < 1.0 {
                    sum += (1.0 - q).powi(3);
                }
            }
        }
    }
    sum as f32
}

/// Evaluate the network in the shader on `feats` (12 floats per sample), for the parity test.
pub fn mlp_eval_gpu(gpu: &Arc<Gpu>, weights: &MlpWeights, feats: &[f32]) -> Vec<[f32; 2]> {
    let n = feats.len() / 12;
    let d = &gpu.device;
    let bgl = make_bgl(d, &[K::Uniform, K::Ro, K::Rw]);
    let pl = pipeline(d, &format!("{MLP_WGSL}\n{MLP_TEST_WGSL}"), "cs_mlp", &bgl);
    let w = ub(d, std::mem::size_of::<MlpWeights>() as u64);
    gpu.queue.write_buffer(&w, 0, bytemuck::bytes_of(weights));
    let f = gpu.storage("feats", (feats.len() * 4) as u64);
    gpu.upload(&f, feats);
    let o = gpu.storage("out", (n * 8) as u64);
    let bg = d.create_bind_group(&BindGroupDescriptor {
        label: None,
        layout: &bgl,
        entries: &[BindGroupEntry { binding: 0, resource: bind(&w) }, BindGroupEntry { binding: 1, resource: bind(&f) }, BindGroupEntry { binding: 2, resource: bind(&o) }],
    });
    let mut enc = d.create_command_encoder(&Default::default());
    {
        let (gx, gy) = groups(n as u32);
        let mut pass = enc.begin_compute_pass(&Default::default());
        pass.set_pipeline(&pl);
        pass.set_bind_group(0, &bg, &[]);
        pass.dispatch_workgroups(gx, gy, 1);
    }
    gpu.queue.submit([enc.finish()]);
    let v: Vec<f32> = gpu.read(&o, n * 2);
    v.chunks(2).map(|c| [c[0], c[1]]).collect()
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

    /// Every module the renderer and the network parity check compile.
    #[test]
    fn every_module_validates() {
        validate("render", &format!("{MLP_WGSL}\n{RENDER_WGSL}"));
        validate("prep", PREP_WGSL);
        validate("liquid", LIQUID_WGSL);
        validate("mlp test", &format!("{MLP_WGSL}\n{MLP_TEST_WGSL}"));
    }
}
