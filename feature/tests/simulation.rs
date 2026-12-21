//! The simulated and liquid volumes on a real device, through the real pass in
//! a render graph: the fluid solver steps inside the frame, writes its band of
//! the density texture, and the march draws it. Asserts physical outcomes on
//! the band (a light gas rises and a heavy one sinks; a liquid keeps its mass
//! and stays down; a collider keeps the liquid out) and writes a frame of each
//! as a PNG into the target directory's scratch (`target/tmp/neural_fluids`)
//! for a visual check. Skips without a GPU adapter.

use std::sync::Arc;

use glam::Vec3;
use helio_core::graph::{ResourceBuilder, ResourceSize};
use helio_core::{
    BufferHandle, BufferKey, GpuCameraUniforms, PassContext, RenderPass, ResourceKey,
    SceneBufferProjection, SceneInput,
};
use helio_pass_neural_fluids::{
    NeuralFluidsObstacleRow, NeuralFluidsPass, NeuralFluidsSettings, NeuralFluidsSimRow,
    NeuralFluidsVolumeRow, LIQUID_SHAPE_KEY, NEURAL_FLUIDS_HDR, NEURAL_FLUIDS_OBSTACLES,
    NEURAL_FLUIDS_VOLUMES, SIMULATED_SHAPE_KEY,
};

const WIDTH: u32 = 320;
const HEIGHT: u32 = 240;
const FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
/// The band's side in these tests (cells along the box's longest side).
const SIDE: u32 = 48;

fn gpu() -> Option<(Arc<wgpu::Device>, Arc<wgpu::Queue>)> {
    pollster::block_on(async {
        let instance = wgpu::Instance::new(helio_core::wgpu_instance_descriptor().with_env());
        let adapter = instance.request_adapter(&Default::default()).await.ok()?;
        // The solver binds up to 14 storage buffers per stage: the adapter's
        // limits, as the engine's device asks.
        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                required_limits: adapter.limits(),
                ..Default::default()
            })
            .await
            .ok()?;
        Some((Arc::new(device), Arc::new(queue)))
    })
}

struct Scene {
    device: Arc<wgpu::Device>,
    queue: Arc<wgpu::Queue>,
    camera: wgpu::Buffer,
    data: GpuCameraUniforms,
    projection: SceneBufferProjection,
    frame: u64,
}

impl SceneInput for Scene {
    fn world_origin(&self) -> glam::DVec3 {
        glam::DVec3::ZERO
    }
    fn device(&self) -> &Arc<wgpu::Device> {
        &self.device
    }
    fn queue(&self) -> &Arc<wgpu::Queue> {
        &self.queue
    }
    fn camera(&self) -> &wgpu::Buffer {
        &self.camera
    }
    fn camera_data(&self) -> &GpuCameraUniforms {
        &self.data
    }
    fn camera_generation(&self) -> u64 {
        0
    }
    fn frame_count(&self) -> u64 {
        self.frame
    }
    fn scene_buffers(&self) -> &SceneBufferProjection {
        &self.projection
    }
}

/// The scene colour the volumes composite over: a plain sky.
struct Sky;

impl RenderPass for Sky {
    fn name(&self) -> &'static str {
        "NeuralFluidsTestSky"
    }
    fn writes(&self) -> &'static [&'static str] {
        &[helio_frame_api::color::SCENE_COLOR]
    }
    fn declare_resources(&self, builder: &mut ResourceBuilder) {
        builder.write_color_raw(helio_frame_api::color::SCENE_COLOR, FORMAT, ResourceSize::MatchSurface);
    }
    fn execute(&mut self, ctx: &mut PassContext) -> helio_core::Result<()> {
        let view: &wgpu::TextureView = ctx
            .registry
            .get(ResourceKey::new(helio_frame_api::color::SCENE_COLOR))
            .expect("the sky's target");
        let mut cmds = ctx.graphics_cmds();
        let _pass = cmds.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("Test Sky"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view,
                resolve_target: None,
                depth_slice: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color { r: 0.18, g: 0.32, b: 0.55, a: 1.0 }),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        Ok(())
    }
}

/// Copies the composited image into a buffer.
struct ReadHdr {
    pipeline: wgpu::ComputePipeline,
    output: wgpu::Buffer,
}

impl RenderPass for ReadHdr {
    fn name(&self) -> &'static str {
        "NeuralFluidsTestReadback"
    }
    fn reads(&self) -> &'static [&'static str] {
        &[NEURAL_FLUIDS_HDR]
    }
    fn declare_resources(&self, builder: &mut ResourceBuilder) {
        builder.read(NEURAL_FLUIDS_HDR);
    }
    fn execute(&mut self, ctx: &mut PassContext) -> helio_core::Result<()> {
        let view: &wgpu::TextureView = ctx
            .registry
            .get(ResourceKey::new(NEURAL_FLUIDS_HDR))
            .expect("the composited image");
        let group = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &self.pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(view) },
                wgpu::BindGroupEntry { binding: 1, resource: self.output.as_entire_binding() },
            ],
        });
        let mut cmds = ctx.graphics_cmds();
        let mut pass = cmds.begin_compute_pass(&Default::default());
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &group, &[]);
        pass.dispatch_workgroups(WIDTH.div_ceil(8), HEIGHT.div_ceil(8), 1);
        Ok(())
    }
}

const READ_SHADER: &str = r#"
@group(0) @binding(0) var image: texture_2d<f32>;
@group(0) @binding(1) var<storage, read_write> out: array<vec4<f32>>;
@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let size = textureDimensions(image);
    if id.x >= size.x || id.y >= size.y { return; }
    out[id.x + id.y * size.x] = textureLoad(image, vec2<i32>(id.xy), 0);
}
"#;

/// A volume row: a box of half extents `half` centred at `centre`, no
/// rotation, its medium glowing so the frame shows it without lights.
fn volume(centre: Vec3, half: Vec3, key: u32, sim: NeuralFluidsSimRow) -> NeuralFluidsVolumeRow {
    let mut row = NeuralFluidsVolumeRow {
        shape_key: key,
        density: 6.0,
        anisotropy: 0.2,
        albedo: [0.9, 0.9, 0.9, 1.0],
        emission: [1.2, 0.75, 0.35, 0.0],
        extent: [half.x, half.y, half.z, 1.0],
        sim,
        ..Default::default()
    };
    for i in 0..3 {
        let mut r = [0.0; 4];
        r[i] = 1.0 / half[i];
        r[3] = -centre[i] / half[i];
        row.inv[i] = r;
    }
    row
}

/// A sphere obstacle row of radius `radius` at `centre`.
fn sphere(centre: Vec3, radius: f32) -> NeuralFluidsObstacleRow {
    let mut inv = [[0.0; 4]; 3];
    for i in 0..3 {
        inv[i][i] = 1.0;
        inv[i][3] = -centre[i];
    }
    NeuralFluidsObstacleRow {
        inv,
        kind: helio_neural_fog_api::shape::SPHERE,
        dims: [radius, 0.0, 0.0],
        softness: 0.0,
        strength: 1.0,
        _pad: [0; 2],
    }
}

struct Harness {
    device: Arc<wgpu::Device>,
    queue: Arc<wgpu::Queue>,
    scene: Scene,
    graph: helio_core::RenderGraph,
    target: wgpu::TextureView,
    depth: wgpu::TextureView,
    output: wgpu::Buffer,
    rows: wgpu::Buffer,
    obstacles: Option<wgpu::Buffer>,
    time: f32,
}

impl Harness {
    fn new(
        device: Arc<wgpu::Device>,
        queue: Arc<wgpu::Queue>,
        rows: &[NeuralFluidsVolumeRow],
        obstacles: &[NeuralFluidsObstacleRow],
    ) -> Harness {
        let eye = Vec3::new(0.0, 1.0, 4.6);
        let view = glam::camera::rh::view::look_at_mat4(eye, Vec3::new(0.0, 1.0, 0.0), Vec3::Y);
        let proj = helio_core::depth::perspective(0.75, WIDTH as f32 / HEIGHT as f32, 0.1);
        let data = GpuCameraUniforms::new(view, proj, eye, 0.1, 100.0, 0, [0.0; 2], proj);
        let buffer = |label: &str, bytes: &[u8], usage: wgpu::BufferUsages| {
            use wgpu::util::DeviceExt;
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some(label), contents: bytes, usage })
        };
        let camera = buffer("camera", bytemuck::cast_slice(&[data; 2]), wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST);
        let storage = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST;
        let rows = buffer("rows", bytemuck::cast_slice(rows), storage);
        let obstacles = (!obstacles.is_empty()).then(|| buffer("obstacles", bytemuck::cast_slice(obstacles), storage));
        let output = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("image"),
            size: (WIDTH * HEIGHT * 16) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let read = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("read"),
            source: wgpu::ShaderSource::Wgsl(READ_SHADER.into()),
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("read"),
            layout: None,
            module: &read,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });
        let settings = NeuralFluidsSettings {
            sim_side: SIDE,
            divisor: 1,
            temporal_blend: 0.5,
            ..NeuralFluidsSettings::default()
        };
        let mut graph = helio_core::RenderGraph::new_with_external_device(&device, &queue);
        graph.add_pass(Box::new(Sky));
        graph.add_pass(Box::new(NeuralFluidsPass::new(&device, FORMAT, settings, false)));
        graph.add_pass(Box::new(ReadHdr { pipeline, output: output.clone() }));
        graph.lock(WIDTH, HEIGHT);
        let texture = |format: wgpu::TextureFormat, usage: wgpu::TextureUsages| {
            device
                .create_texture(&wgpu::TextureDescriptor {
                    label: None,
                    size: wgpu::Extent3d { width: WIDTH, height: HEIGHT, depth_or_array_layers: 1 },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format,
                    usage,
                    view_formats: &[],
                })
                .create_view(&Default::default())
        };
        let target = texture(FORMAT, wgpu::TextureUsages::RENDER_ATTACHMENT);
        // Reversed depth: zeros (as made) are infinitely far.
        let depth = texture(
            wgpu::TextureFormat::Depth32Float,
            wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        );
        let scene = Scene {
            device: device.clone(),
            queue: queue.clone(),
            camera,
            data,
            projection: SceneBufferProjection::empty(),
            frame: 0,
        };
        Harness { device, queue, scene, graph, target, depth, output, rows, obstacles, time: 0.0 }
    }

    /// One frame of `dt` seconds of the scene's clock.
    fn frame(&mut self, dt: f32) {
        let mut handles = vec![(
            BufferKey::of(NEURAL_FLUIDS_VOLUMES),
            BufferHandle {
                buffer: self.rows.clone(),
                epoch: 1,
                row_bytes: std::mem::size_of::<NeuralFluidsVolumeRow>() as u64,
                content_generation: 1,
            },
        )];
        if let Some(o) = &self.obstacles {
            handles.push((
                BufferKey::of(NEURAL_FLUIDS_OBSTACLES),
                BufferHandle {
                    buffer: o.clone(),
                    epoch: 1,
                    row_bytes: std::mem::size_of::<NeuralFluidsObstacleRow>() as u64,
                    content_generation: 1,
                },
            ));
        }
        self.scene.projection = SceneBufferProjection::from_handles(handles);
        self.time += dt;
        self.graph.set_frame_clock(self.time, dt);
        self.graph.set_delta_time(dt);
        self.scene.frame += 1;
        self.graph.execute(&self.scene, &self.target, &self.depth).expect("frame");
        // The host's poll: readbacks and compiles land between frames.
        let _ = self.device.poll(wgpu::PollType::Poll);
    }

    fn pass(&self) -> &NeuralFluidsPass {
        self.graph.find_pass::<NeuralFluidsPass>().expect("the pass")
    }

    /// Frames of no time until the solver for row 0 is live and its band
    /// written (kernels compile off the frame, the rows arrive by readback).
    fn warm_up(&mut self) {
        let started = std::time::Instant::now();
        while !(self.pass().simulations().is_live(0) && !self.pass().simulations().compiling()) {
            assert!(started.elapsed().as_secs() < 300, "the solver never went live");
            self.frame(0.0);
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        // the initial fill (a worker's) and one written band
        for _ in 0..4 {
            std::thread::sleep(std::time::Duration::from_millis(50));
            self.frame(0.0);
        }
        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
    }

    /// The band of row 0: `SIDE^3` densities, x fastest.
    fn band(&self) -> Vec<f32> {
        let texture = self.pass().sim_density().expect("a band");
        let bytes_per_row = (SIDE * 8).next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
        let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: (bytes_per_row * SIDE * SIDE) as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut enc = self.device.create_command_encoder(&Default::default());
        enc.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo { texture, mip_level: 0, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
            wgpu::TexelCopyBufferInfo {
                buffer: &staging,
                layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(bytes_per_row), rows_per_image: Some(SIDE) },
            },
            wgpu::Extent3d { width: SIDE, height: SIDE, depth_or_array_layers: SIDE },
        );
        self.queue.submit([enc.finish()]);
        let data = map(&self.device, &staging);
        // Each row is padded to the copy alignment; keep the first SIDE texels.
        data.chunks_exact(bytes_per_row as usize)
            .flat_map(|row| {
                let halves: &[u16] = bytemuck::cast_slice(&row[..(SIDE * 8) as usize]);
                halves.iter().step_by(4).map(|&h| f16_to_f32(h)).collect::<Vec<_>>()
            })
            .collect()
    }

    // The frame goes to the target directory's scratch, not a project: the
    // disk directly.
    #[allow(clippy::disallowed_methods)]
    fn save_png(&self, name: &str) -> std::path::PathBuf {
        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
        let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: self.output.size(),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut enc = self.device.create_command_encoder(&Default::default());
        enc.copy_buffer_to_buffer(&self.output, 0, &staging, 0, self.output.size());
        self.queue.submit([enc.finish()]);
        let data = map(&self.device, &staging);
        let pixels: &[[f32; 4]] = bytemuck::cast_slice(&data);
        let rgb: Vec<u8> = pixels
            .iter()
            .flat_map(|p| {
                [p[0], p[1], p[2]].map(|c| {
                    let c = c.max(0.0);
                    // Reinhard, then sRGB-ish gamma.
                    ((c / (1.0 + c)).powf(1.0 / 2.2) * 255.0).round() as u8
                })
            })
            .collect();
        let dir = scratch();
        let path = dir.join(format!("{name}.png"));
        let file = std::io::BufWriter::new(std::fs::File::create(&path).expect("png file"));
        let mut encoder = png::Encoder::new(file, WIDTH, HEIGHT);
        encoder.set_color(png::ColorType::Rgb);
        encoder.set_depth(png::BitDepth::Eight);
        encoder.write_header().unwrap().write_image_data(&rgb).unwrap();
        println!("frame: {}", path.display());
        path
    }
}

/// `<target dir>/tmp/neural_fluids`: the shared target's scratch, never the
/// source tree.
#[allow(clippy::disallowed_methods)] // the target directory, not a project
fn scratch() -> std::path::PathBuf {
    // CARGO_TARGET_TMPDIR is the target directory's `tmp` for integration tests.
    let dir = std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join("neural_fluids");
    std::fs::create_dir_all(&dir).expect("scratch dir");
    dir
}

fn map(device: &wgpu::Device, buffer: &wgpu::Buffer) -> Vec<u8> {
    let (tx, rx) = std::sync::mpsc::channel();
    buffer.slice(..).map_async(wgpu::MapMode::Read, move |r| tx.send(r).unwrap());
    device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    rx.recv().unwrap().unwrap();
    let out = buffer.slice(..).get_mapped_range().unwrap().to_vec();
    buffer.unmap();
    out
}

fn f16_to_f32(h: u16) -> f32 {
    let sign = if h & 0x8000 != 0 { -1.0 } else { 1.0 };
    let exp = ((h >> 10) & 0x1f) as i32;
    let frac = (h & 0x3ff) as f32;
    match exp {
        0 => sign * frac * 2f32.powi(-24),
        31 => if frac == 0.0 { sign * f32::INFINITY } else { f32::NAN },
        e => sign * (1.0 + frac / 1024.0) * 2f32.powi(e - 15),
    }
}

/// Total density and its centre's height (0..1 of the band) of a band.
fn mass_and_height(band: &[f32]) -> (f64, f64) {
    let n = SIDE as usize;
    let (mut mass, mut moment) = (0.0f64, 0.0f64);
    for (i, &v) in band.iter().enumerate() {
        let y = (i / n) % n;
        mass += v as f64;
        moment += v as f64 * (y as f64 + 0.5) / n as f64;
    }
    (mass, if mass > 0.0 { moment / mass } else { 0.0 })
}

/// Mean density over the band texels inside a ball (band coordinates 0..1).
fn mean_in_ball(band: &[f32], centre: Vec3, radius: f32) -> f32 {
    let n = SIDE as usize;
    let (mut sum, mut count) = (0.0f32, 0u32);
    for (i, &v) in band.iter().enumerate() {
        let p = Vec3::new((i % n) as f32, ((i / n) % n) as f32, (i / (n * n)) as f32);
        let uvw = (p + 0.5) / n as f32;
        if (uvw - centre).length() < radius {
            sum += v;
            count += 1;
        }
    }
    sum / count.max(1) as f32
}

fn gas(density: f32, emitter_y: f32) -> NeuralFluidsSimRow {
    NeuralFluidsSimRow {
        medium: [density, 0.0, 0.0, 0.0],
        emitter: [0.0, emitter_y, 0.0, 0.18],
        emitter_velocity: [0.0, 0.0, 0.0, 20.0],
        domain: [0.0, 0.0, 0.0, 0.0],
    }
}

fn pool(fill: f32) -> NeuralFluidsSimRow {
    NeuralFluidsSimRow {
        medium: [1000.0, 0.0, 0.0, 0.0],
        emitter: [0.0; 4],
        emitter_velocity: [0.0; 4],
        domain: [fill, 0.0, 0.0, 0.0],
    }
}

/// The emitter's band height (0..1) for an emitter at `y` of the box's -1..1.
fn band_height(y: f32) -> f64 {
    (y as f64 + 1.0) * 0.5
}

#[test]
fn a_light_gas_rises_and_a_heavy_one_sinks() {
    let Some((device, queue)) = gpu() else {
        eprintln!("no GPU adapter: skipped");
        return;
    };
    let centre = Vec3::new(0.0, 1.0, 0.0);
    let half = Vec3::splat(1.0);
    let mut heights = Vec::new();
    for (name, density, emitter_y) in [("gas_light", 0.4, -0.6), ("gas_heavy", 2.5, 0.6)] {
        let rows = [volume(centre, half, SIMULATED_SHAPE_KEY, gas(density, emitter_y))];
        let mut h = Harness::new(device.clone(), queue.clone(), &rows, &[]);
        h.warm_up();
        let mut trace = Vec::new();
        for frame in 0..90 {
            h.frame(1.0 / 60.0);
            if frame % 30 == 29 {
                let _ = device.poll(wgpu::PollType::wait_indefinitely());
                trace.push(mass_and_height(&h.band()));
            }
        }
        h.save_png(name);
        println!("{name}: the solver holds {:.1} MB at {SIDE}^3", h.pass().simulations().bytes() as f64 / (1u64 << 20) as f64);
        println!("{name}: (mass, centre height) every 30 frames: {trace:?}; emitter at {}", band_height(emitter_y));
        let (mass, height) = *trace.last().unwrap();
        assert!(mass > 10.0, "{name}: the emitter put gas in ({mass})");
        assert!(trace.iter().all(|(m, _)| m.is_finite()));
        heights.push((height, band_height(emitter_y)));
    }
    let (light, light_emitter) = heights[0];
    let (heavy, heavy_emitter) = heights[1];
    assert!(light > light_emitter + 0.1, "the light gas rose from its emitter: {light} vs {light_emitter}");
    assert!(heavy < heavy_emitter - 0.1, "the heavy gas sank from its emitter: {heavy} vs {heavy_emitter}");
}

#[test]
fn a_liquid_keeps_its_mass_stays_down_and_a_collider_keeps_it_out() {
    let Some((device, queue)) = gpu() else {
        eprintln!("no GPU adapter: skipped");
        return;
    };
    let centre = Vec3::new(0.0, 1.0, 0.0);
    let half = Vec3::splat(1.0);
    // The ball sits inside the pool: its centre at 0.25 of the box's height.
    let ball_centre = Vec3::new(0.0, 0.5, 0.0);
    let ball_band = Vec3::new(0.5, 0.25, 0.5);
    let mut inside = Vec::new();
    for (name, obstacles) in [("liquid_pool", vec![]), ("liquid_pool_collider", vec![sphere(ball_centre, 0.3)])] {
        let rows = [volume(centre, half, LIQUID_SHAPE_KEY, pool(0.5))];
        let mut h = Harness::new(device.clone(), queue.clone(), &rows, &obstacles);
        h.warm_up();
        // One step derives the fill's density.
        h.frame(1.0 / 60.0);
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        let (start_mass, start_height) = mass_and_height(&h.band());
        let mut trace = vec![(start_mass, start_height)];
        for frame in 0..120 {
            h.frame(1.0 / 60.0);
            if frame % 40 == 39 {
                let _ = device.poll(wgpu::PollType::wait_indefinitely());
                trace.push(mass_and_height(&h.band()));
            }
        }
        h.save_png(name);
        let band = h.band();
        let (mass, height) = mass_and_height(&band);
        let ball = mean_in_ball(&band, ball_band, 0.1);
        println!("{name}: (mass, centre height): {trace:?}; mean density in the ball's core {ball:.3}");
        assert!(start_mass > 1000.0, "{name}: the fill arrived ({start_mass})");
        assert!(
            (mass - start_mass).abs() / start_mass < 0.1,
            "{name}: the liquid kept its mass within 10 %: {start_mass} -> {mass}"
        );
        assert!(height < 0.35, "{name}: the liquid stays at the bottom (centre at {height})");
        inside.push(ball);
    }
    let (open, blocked) = (inside[0], inside[1]);
    assert!(open > 0.5, "without the collider the ball's place is liquid ({open})");
    assert!(blocked < 0.2 * open, "the collider keeps the liquid out ({blocked} vs {open})");
}

/// The centre of a band's density along `axis` (0..1).
fn centre_along(band: &[f32], axis: usize) -> f64 {
    let n = SIDE as usize;
    let (mut mass, mut moment) = (0.0f64, 0.0f64);
    for (i, &v) in band.iter().enumerate() {
        let c = [i % n, (i / n) % n, i / (n * n)][axis];
        mass += v as f64;
        moment += v as f64 * (c as f64 + 0.5) / n as f64;
    }
    if mass > 0.0 { moment / mass } else { 0.0 }
}

/// A box turned a quarter turn about the frame's z: its own y axis points
/// along the frame's -x, so its fill (the low half of its own height) is a
/// standing column against one wall. Gravity, mapped into the box's axes,
/// pulls along its own -x: the column collapses (a dam break) and spreads
/// along the box's own y.
#[test]
fn a_liquid_column_collapses_under_gravity_in_a_turned_box() {
    let Some((device, queue)) = gpu() else {
        eprintln!("no GPU adapter: skipped");
        return;
    };
    let centre = Vec3::new(0.0, 1.0, 0.0);
    let axes = [Vec3::Y, -Vec3::X, Vec3::Z];
    let mut row = volume(centre, Vec3::ONE, LIQUID_SHAPE_KEY, pool(0.5));
    for (i, a) in axes.iter().enumerate() {
        row.inv[i] = [a.x, a.y, a.z, -a.dot(centre)];
    }
    let mut h = Harness::new(device.clone(), queue.clone(), &[row], &[]);
    h.warm_up();
    h.frame(1.0 / 60.0);
    let _ = device.poll(wgpu::PollType::wait_indefinitely());
    let band = h.band();
    let (start_mass, _) = mass_and_height(&band);
    let start = (centre_along(&band, 0), centre_along(&band, 1));
    let mut trace = vec![start];
    for frame in 0..150 {
        h.frame(1.0 / 60.0);
        if frame % 50 == 49 {
            let _ = device.poll(wgpu::PollType::wait_indefinitely());
            let band = h.band();
            trace.push((centre_along(&band, 0), centre_along(&band, 1)));
        }
    }
    h.save_png("liquid_dam_break");
    let band = h.band();
    let (mass, _) = mass_and_height(&band);
    let end = (centre_along(&band, 0), centre_along(&band, 1));
    println!("liquid dam break: mass {start_mass:.0} -> {mass:.0}; centre (own x = frame up, own y): {trace:?}");
    assert!(start_mass > 1000.0, "the fill arrived ({start_mass})");
    assert!(
        (mass - start_mass).abs() / start_mass < 0.1,
        "the liquid kept its mass within 10 %: {start_mass} -> {mass}"
    );
    assert!((start.0 - 0.5).abs() < 0.05, "the column stands the box's full height at the start ({})", start.0);
    assert!(end.0 < 0.35, "the column fell along the box's own -x, the frame's down ({})", end.0);
    assert!(end.1 > start.1 + 0.1, "and spread along its own y ({} -> {})", start.1, end.1);
}
