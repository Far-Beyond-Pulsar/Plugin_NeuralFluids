//! The simulated and liquid volumes on a real device, through the real pass in
//! a render graph: the fluid solver steps inside the frame, writes its band of
//! the density texture, and the march draws it. Asserts physical outcomes on
//! the band (a light gas rises and a heavy one sinks; a liquid keeps its mass
//! and stays down; a collider keeps the liquid out) and writes a frame of each
//! as a PNG into the target directory's scratch (`target/tmp/neural_fluids`)
//! for a visual check. Skips without a GPU adapter.

use std::sync::{Arc, Mutex, MutexGuard};

use glam::Vec3;
use helio_core::graph::ports::{Access, Buffer, Io, Port, PortDecl, Ports, Texture};
use helio_core::graph::PassIo;
use helio_core::{
    BufferHandle, Demands, GpuCameraUniforms, PassContext, PortReads, PrepareContext, RenderPass,
    SceneBufferProjection, SceneInput,
};
use helio_frame_api::air_light;
use helio_frame_api::collision::{shape, PlacedCollider};
use helio_frame_api::color::SCENE_COLOR;
use helio_frame_api::lighting::sky::{SKY_FRAME, SKY_FRAME_BYTES};
use helio_frame_api::lighting::sun_transmittance;
use helio_frame_api::media::{LayerRows, Media};
use helio_frame_api::rays::stream::{
    RayClass, SceneHit, SceneRay, Stream, StreamBuffers, StreamPorts, TracerId,
};
use helio_light_api::{GpuLight, LightType, SCENE_LIGHTS};
use helio_pass_neural_fluids::rays::NeuralFluidsRaysPass;
use helio_pass_neural_fluids::{
    NeuralFluidsDensityPass, NeuralFluidsPass, NeuralFluidsSettings, NeuralFluidsSimRow,
    NeuralFluidsVolumeRow, LIQUID_SHAPE_KEY, NEURAL_FLUIDS_OBSTACLE_ROWS, NEURAL_FLUIDS_VOLUMES,
    NEURAL_FLUIDS_VOLUME_ROWS, SIMULATED_SHAPE_KEY,
};

const WIDTH: u32 = 320;
const HEIGHT: u32 = 240;
const FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
/// The band's side in these tests (cells along the box's longest side).
const SIDE: u32 = 48;

fn gpu() -> Option<(Arc<wgpu::Device>, Arc<wgpu::Queue>)> {
    gpu_binding(None)
}

/// A device that binds at most `storage` buffers per stage, when that is said.
fn gpu_binding(storage: Option<u32>) -> Option<(Arc<wgpu::Device>, Arc<wgpu::Queue>)> {
    pollster::block_on(async {
        let instance = wgpu::Instance::new(helio_core::wgpu_instance_descriptor().with_env());
        let adapter = instance.request_adapter(&Default::default()).await.ok()?;
        // The solver binds up to 14 storage buffers per stage: the adapter's
        // limits, as the engine's device asks.
        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                required_limits: binding_at_most(adapter.limits(), storage),
                ..Default::default()
            })
            .await
            .ok()?;
        Some((Arc::new(device), Arc::new(queue)))
    })
}

/// `limits`, with at most `storage` storage buffers in any stage.
fn binding_at_most(limits: wgpu::Limits, storage: Option<u32>) -> wgpu::Limits {
    let Some(most) = storage else {
        return limits;
    };
    wgpu::Limits {
        max_storage_buffers_per_shader_stage: most,
        max_storage_buffers_in_vertex_stage: most,
        max_storage_buffers_in_fragment_stage: most,
        ..limits
    }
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
struct Sky {
    decls: Vec<PortDecl>,
    color: Port<Texture>,
}

struct SkyPorts {
    color: Port<Texture>,
}

impl Ports for SkyPorts {
    fn declare(io: &mut Io) -> Self {
        Self {
            color: io.write("color", SCENE_COLOR, Access::ColorAttachment),
        }
    }
}

impl Sky {
    fn new() -> Self {
        let (decls, ports) = SkyPorts::declared(Vec::new());
        Self {
            decls,
            color: ports.color,
        }
    }
}

impl RenderPass for Sky {
    fn name(&self) -> &'static str {
        "NeuralFluidsTestSky"
    }
    fn ports(&self) -> &[PortDecl] {
        &self.decls
    }
    fn execute(&mut self, ctx: &mut PassContext) -> helio_core::Result<()> {
        let view = ctx.view(self.color);
        let mut cmds = ctx.graphics_cmds();
        let _pass = cmds.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("Test Sky"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &view,
                resolve_target: None,
                depth_slice: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color {
                        r: 0.18,
                        g: 0.32,
                        b: 0.55,
                        a: 1.0,
                    }),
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

struct ReadPorts {
    color: Port<Texture>,
}

impl Ports for ReadPorts {
    fn declare(io: &mut Io) -> Self {
        Self {
            color: io.read("color", SCENE_COLOR),
        }
    }
}

/// Copies the composited image into a buffer.
struct ReadHdr {
    decls: Vec<PortDecl>,
    color: Port<Texture>,
    pipeline: wgpu::ComputePipeline,
    output: wgpu::Buffer,
}

impl ReadHdr {
    fn new(pipeline: wgpu::ComputePipeline, output: wgpu::Buffer) -> Self {
        let (decls, ports) = ReadPorts::declared(Vec::new());
        Self {
            decls,
            color: ports.color,
            pipeline,
            output,
        }
    }
}

impl RenderPass for ReadHdr {
    fn name(&self) -> &'static str {
        "NeuralFluidsTestReadback"
    }
    fn ports(&self) -> &[PortDecl] {
        &self.decls
    }
    fn execute(&mut self, ctx: &mut PassContext) -> helio_core::Result<()> {
        let view = ctx.view(self.color);
        let group = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &self.pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: self.output.as_entire_binding(),
                },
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

/// The pass in the graph, still in the test's hands: its solvers and density
/// are read between frames.
struct Shared<P> {
    decls: Vec<PortDecl>,
    pass: Arc<Mutex<P>>,
}

impl<P: RenderPass> Shared<P> {
    fn new(pass: P) -> Self {
        Self {
            decls: pass.ports().to_vec(),
            pass: Arc::new(Mutex::new(pass)),
        }
    }

    fn lock(&self) -> MutexGuard<'_, P> {
        self.pass.lock().unwrap_or_else(|e| e.into_inner())
    }
}

impl<P: RenderPass + 'static> RenderPass for Shared<P> {
    fn name(&self) -> &'static str {
        self.lock().name()
    }
    fn ports(&self) -> &[PortDecl] {
        &self.decls
    }
    fn declare_frame_demands(&mut self, ctx: &PrepareContext, demands: &mut Demands<'_>) {
        self.lock().declare_frame_demands(ctx, demands);
    }
    fn is_member(&mut self, scene: &mut helio_core::graph::SceneContent<'_>) -> bool {
        self.lock().is_member(scene)
    }
    fn on_leave(&mut self, device: &wgpu::Device) {
        self.lock().on_leave(device);
    }
    fn prepare(&mut self, ctx: &PrepareContext) -> helio_core::Result<()> {
        self.lock().prepare(ctx)
    }
    fn execute(&mut self, ctx: &mut PassContext) -> helio_core::Result<()> {
        self.lock().execute(ctx)
    }
    fn publish(&self, ports: &mut PassIo<'_>) {
        self.lock().publish(ports);
    }
    fn on_resize(&mut self, device: &wgpu::Device, size: helio_core::RenderSize) {
        self.lock().on_resize(device, size);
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
fn sphere(centre: Vec3, radius: f32) -> PlacedCollider {
    let mut inv = [[0.0; 4]; 3];
    for i in 0..3 {
        inv[i][i] = 1.0;
        inv[i][3] = -centre[i];
    }
    PlacedCollider {
        inv,
        centre: [centre.x, centre.y, centre.z, 0.0],
        kind: shape::SPHERE,
        dims: [radius, 0.0, 0.0, 0.0],
        ..PlacedCollider::default()
    }
}

struct AirPorts {
    volume: Port<Texture>,
}

impl Ports for AirPorts {
    fn declare(io: &mut Io) -> Self {
        Self {
            volume: io.publish("air_light", air_light::VOLUME),
        }
    }
}

/// Stands for the frame's light in the air: the same everywhere.
struct EvenAirLight {
    decls: Vec<PortDecl>,
    volume: Port<Texture>,
    view: wgpu::TextureView,
}

impl EvenAirLight {
    /// `light` in powers of two (its halves' exponents alone).
    fn new(device: &wgpu::Device, queue: &wgpu::Queue, light: [f32; 3]) -> Self {
        use wgpu::util::DeviceExt;
        let [r, g, b] = light.map(|c| ((c.log2() as i32 + 15) as u16) << 10);
        let texture = device.create_texture_with_data(
            queue,
            &wgpu::TextureDescriptor {
                label: Some("even air light"),
                size: wgpu::Extent3d::default(),
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D3,
                format: air_light::FORMAT,
                usage: wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
                texture_binding_view_dimension: None,
            },
            wgpu::util::TextureDataOrder::LayerMajor,
            bytemuck::cast_slice(&[r, g, b, 0]),
        );
        let (decls, ports) = AirPorts::declared(Vec::new());
        Self {
            decls,
            volume: ports.volume,
            view: texture.create_view(&Default::default()),
        }
    }
}

impl RenderPass for EvenAirLight {
    fn name(&self) -> &'static str {
        "EvenAirLight"
    }
    fn ports(&self) -> &[PortDecl] {
        &self.decls
    }
    fn execute(&mut self, ctx: &mut PassContext) -> helio_core::Result<()> {
        ctx.publish_view(self.volume, &self.view);
        Ok(())
    }
}

/// km: the test planet's radius and its air's top.
const GROUND: f32 = 6360.0;
const AIR_TOP: f32 = 6460.0;
/// What its air absorbs per km, by channel, the same at every height.
const AIR_ABSORBS: [f32; 3] = [0.001, 0.004, 0.008];

/// Stands for the atmosphere: the eye on the ground under air that only
/// absorbs ([`AIR_ABSORBS`]).
struct Atmosphere {
    decls: Vec<PortDecl>,
    frame: Port<Buffer>,
    buffer: wgpu::Buffer,
}

impl Atmosphere {
    fn new(device: &wgpu::Device) -> Self {
        use wgpu::util::DeviceExt;
        // `SkyFrame`: the planet's centre from the eye, active; the sun's
        // cosine; then `SkyMedium`.
        let mut words = vec![0.0_f32; SKY_FRAME_BYTES as usize / 4];
        words[..4].copy_from_slice(&[0.0, -GROUND, 0.0, 1.0]);
        words[7] = 0.004675_f32.cos();
        let medium = &mut words[16..44];
        medium[7] = 1.0;
        medium[11] = 1e9;
        medium[12..15].copy_from_slice(&AIR_ABSORBS);
        medium[23] = 1.0;
        medium[24..26].copy_from_slice(&[GROUND, AIR_TOP]);
        medium[27] = f32::from_bits(1);
        let buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("sky frame"),
            contents: bytemuck::cast_slice(&words),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::STORAGE,
        });
        let mut io = Io::default();
        let frame = io.publish("sky_frame", SKY_FRAME);
        Self {
            decls: io.into_ports(),
            frame,
            buffer,
        }
    }

    /// What it leaves of a sun `cos_zenith` from straight up.
    fn leaves(cos_zenith: f32) -> [f32; 3] {
        let across = GROUND * GROUND * (1.0 - cos_zenith * cos_zenith);
        let through = (AIR_TOP * AIR_TOP - across).sqrt() - GROUND * cos_zenith;
        AIR_ABSORBS.map(|absorbs| (-absorbs * through).exp())
    }
}

impl RenderPass for Atmosphere {
    fn name(&self) -> &'static str {
        "NeuralFluidsTestAtmosphere"
    }
    fn ports(&self) -> &[PortDecl] {
        &self.decls
    }
    fn publish(&self, ports: &mut PassIo<'_>) {
        ports.publish_buffer(self.frame, &self.buffer);
    }
    fn execute(&mut self, _ctx: &mut PassContext) -> helio_core::Result<()> {
        Ok(())
    }
}

/// Stands for the owner of the frame's sun: places the low part of the sun
/// transmittance round the eye along the light from `toward` and empties it.
struct Sun {
    decls: Vec<PortDecl>,
    map: Port<Texture>,
    frame: Port<Buffer>,
    maps: sun_transmittance::Maps,
    toward: Vec3,
    empty: wgpu::RenderPipeline,
}

const EMPTY_SHADER: &str = r#"
//!use sun_transmittance
//!use sun_transmittance_writer
// Declared for the shared lookup, which this module never calls.
@group(0) @binding(0) var sun_transmittance_map: texture_2d<f32>;
@group(0) @binding(1) var<uniform> sun_transmittance_frame: SunTransmittanceFrame;
@vertex
fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    return vec4<f32>(f32((i << 1u) & 2u) * 2.0 - 1.0, f32(i & 2u) * 2.0 - 1.0, 0.0, 1.0);
}
@fragment
fn fs() -> @location(0) vec4<f32> { return sun_low_nothing(); }
"#;

/// The maps' light at `points` (relative to the eye): both cascades, the near
/// one alone, the far one alone.
const PROBE_SHADER: &str = r#"
//!use sun_transmittance
@group(0) @binding(0) var sun_transmittance_map: texture_2d<f32>;
@group(0) @binding(1) var<uniform> sun_transmittance_frame: SunTransmittanceFrame;
@group(0) @binding(2) var<storage, read> points: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> out: array<vec4<f32>>;
@compute @workgroup_size(1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let p = points[id.x].xyz;
    let maps = sun_transmittance_frame.low;
    let first = vec2<i32>(0, i32(maps.up.w));
    let near = sun_transmittance_cascade(maps, p * 0.001, maps.near, first, true);
    let far = sun_transmittance_cascade(maps, p * 0.001, maps.far, first + vec2<i32>(i32(maps.forward.w), 0), true);
    out[id.x] = vec4<f32>(sun_transmittance_low(p), near.x, far.x, 0.0);
}
"#;

impl Sun {
    fn new(device: &wgpu::Device, toward: Vec3) -> Self {
        let module = helio_core::shader::module_with(
            device,
            "empty",
            EMPTY_SHADER,
            &[
                sun_transmittance::SNIPPET,
                sun_transmittance::WRITER_SNIPPET,
            ],
        );
        let empty = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("empty"),
            layout: None,
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: Some("vs"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: Some("fs"),
                compilation_options: Default::default(),
                targets: &[Some(sun_transmittance::FORMAT.into())],
            }),
            primitive: Default::default(),
            depth_stencil: None,
            multisample: Default::default(),
            multiview_mask: None,
            cache: None,
        });
        let maps = sun_transmittance::Maps::new(device, vec![NEURAL_FLUIDS_VOLUMES]);
        let mut io = Io::default();
        let map = io.publish("map", sun_transmittance::MAP);
        let frame = io.publish("frame", sun_transmittance::FRAME);
        Self {
            decls: io.into_ports(),
            map,
            frame,
            maps,
            toward,
            empty,
        }
    }
}

impl RenderPass for Sun {
    fn name(&self) -> &'static str {
        "NeuralFluidsTestSun"
    }
    fn ports(&self) -> &[PortDecl] {
        &self.decls
    }
    fn publish(&self, ports: &mut PassIo<'_>) {
        ports.publish_view(self.map, &self.maps.map);
        ports.publish_buffer(self.frame, &self.maps.frame);
    }
    fn execute(&mut self, ctx: &mut PassContext) -> helio_core::Result<()> {
        let forward = -self.toward.normalize();
        let right = forward.cross(Vec3::Z).normalize();
        let up = forward.cross(right);
        let [near, far] = sun_transmittance::LOW_HALF_METRES.map(|m| m / 1000.0);
        let low = [
            right.extend(1.0),
            up.extend(sun_transmittance::HIGH_SIDE as f32),
            forward.extend(sun_transmittance::LOW_SIDE as f32),
            Vec3::ZERO.extend(near),
            Vec3::ZERO.extend(far),
        ];
        ctx.queue.write_buffer(
            &self.maps.frame,
            sun_transmittance::MAPS_BYTES,
            bytemuck::cast_slice(&low),
        );
        let mut cmds = ctx.graphics_cmds();
        let mut pass = self.maps.draw_low(&mut cmds, "empty");
        pass.set_pipeline(&self.empty);
        for cascade in 0..2 {
            sun_transmittance::Maps::low_viewport(&mut pass, cascade);
            pass.draw(0..3, 0..1);
        }
        Ok(())
    }
}

/// What a harness's scene holds beside its volumes.
#[derive(Default)]
struct Light {
    /// Rays that cross the media, traced each frame.
    rays: Vec<SceneRay>,
    /// The light the air holds, everywhere.
    air: Option<[f32; 3]>,
    /// The way to the sun whose low media maps the volumes draw into.
    sun: Option<Vec3>,
    /// A white sun in the light list, by the way to it.
    white_sun: Option<Vec3>,
    /// The frame has an [`Atmosphere`].
    atmosphere: bool,
}

/// What the colliders did to a solver's grid.
struct Walls {
    dims: [usize; 3],
    dx: f32,
    count: u32,
    labels: Vec<u32>,
    solid: Vec<u32>,
    velocity: [Vec<f32>; 3],
}

impl Walls {
    fn cell(&self, c: [usize; 3]) -> usize {
        c[0] + self.dims[0] * (c[1] + self.dims[1] * c[2])
    }
    fn solids(&self) -> usize {
        self.labels
            .iter()
            .filter(|&&l| l == nf_solver::SOLID)
            .count()
    }
    /// Every face along `axis` between a solid cell and a free one: its centre
    /// in grid metres and its velocity.
    fn wall_faces(&self, axis: usize) -> Vec<(Vec3, f32)> {
        let mut size = self.dims;
        size[axis] += 1;
        let mut out = Vec::new();
        for z in 0..self.dims[2] {
            for y in 0..self.dims[1] {
                for x in 0..self.dims[0] {
                    let hi = [x, y, z];
                    if hi[axis] == 0 {
                        continue;
                    }
                    let mut lo = hi;
                    lo[axis] -= 1;
                    let solid = |c| self.labels[self.cell(c)] == nf_solver::SOLID;
                    if solid(lo) != solid(hi) {
                        let mut p = Vec3::new(x as f32, y as f32, z as f32) + 0.5;
                        p[axis] -= 0.5;
                        out.push((
                            p * self.dx,
                            self.velocity[axis][x + size[0] * (y + size[1] * z)],
                        ));
                    }
                }
            }
        }
        out
    }
    /// Mean velocity along `axis` over the free cells within `radius` of `p`
    /// (grid metres).
    fn medium(&self, axis: usize, p: Vec3, radius: f32) -> f32 {
        let mut size = self.dims;
        size[axis] += 1;
        let (mut sum, mut n) = (0.0, 0);
        for (i, &l) in self.labels.iter().enumerate() {
            let c = [
                i % self.dims[0],
                (i / self.dims[0]) % self.dims[1],
                i / (self.dims[0] * self.dims[1]),
            ];
            let x = (Vec3::new(c[0] as f32, c[1] as f32, c[2] as f32) + 0.5) * self.dx;
            if l != nf_solver::SOLID && (x - p).length() < radius {
                let mut hi = c;
                hi[axis] += 1;
                for f in [c, hi] {
                    sum += self.velocity[axis][f[0] + size[0] * (f[1] + size[1] * f[2])];
                    n += 1;
                }
            }
        }
        sum / n.max(1) as f32
    }
}

struct Harness {
    device: Arc<wgpu::Device>,
    queue: Arc<wgpu::Queue>,
    scene: Scene,
    graph: helio_core::RenderGraph,
    fluids: Arc<Mutex<NeuralFluidsPass>>,
    density: Arc<Mutex<NeuralFluidsDensityPass>>,
    target: wgpu::TextureView,
    depth: wgpu::TextureView,
    output: wgpu::Buffer,
    rows: wgpu::Buffer,
    lights: Option<wgpu::Buffer>,
    obstacles: Option<wgpu::Buffer>,
    /// The obstacle rows' content generation (the join's, when it writes).
    obstacles_generation: u64,
    sun: Option<sun_transmittance::Maps>,
    /// The hits of the light's rays.
    hits: Option<wgpu::Buffer>,
    time: f32,
}

/// Stands for a consumer of ray streams: the same rays each frame, their
/// hits emptied.
struct Rays {
    decls: Vec<PortDecl>,
    ports: StreamPorts,
    stream: Stream,
    buffers: StreamBuffers,
}

impl Rays {
    fn new(device: &wgpu::Device, queue: &wgpu::Queue, rays: &[SceneRay]) -> Self {
        let stream = Stream::new("test_rays", RayClass::Nearest, rays.len() as u32).through_media();
        let buffers = StreamBuffers::new(device, &stream);
        buffers.set_count(queue, rays.len() as u32);
        queue.write_buffer(&buffers.rays, 0, bytemuck::cast_slice(rays));
        let mut io = Io::default();
        let ports = stream.declare_owner(&mut io);
        Self {
            decls: io.into_ports(),
            ports,
            stream,
            buffers,
        }
    }
}

impl RenderPass for Rays {
    fn name(&self) -> &'static str {
        "NeuralFluidsTestRays"
    }
    fn ports(&self) -> &[PortDecl] {
        &self.decls
    }
    fn publish(&self, io: &mut helio_core::PassIo<'_>) {
        self.buffers.publish(&self.ports, io);
    }
    fn execute(&mut self, ctx: &mut PassContext) -> helio_core::Result<()> {
        self.buffers.clear(&mut ctx.graphics_cmds());
        Ok(())
    }
}

impl Harness {
    fn new(
        device: Arc<wgpu::Device>,
        queue: Arc<wgpu::Queue>,
        rows: &[NeuralFluidsVolumeRow],
        obstacles: &[PlacedCollider],
    ) -> Harness {
        Self::lit(device, queue, rows, obstacles, Light::default())
    }

    /// A harness in this light.
    fn lit(
        device: Arc<wgpu::Device>,
        queue: Arc<wgpu::Queue>,
        rows: &[NeuralFluidsVolumeRow],
        obstacles: &[PlacedCollider],
        light: Light,
    ) -> Harness {
        let eye = Vec3::new(0.0, 1.0, 4.6);
        let view = glam::camera::rh::view::look_at_mat4(eye, Vec3::new(0.0, 1.0, 0.0), Vec3::Y);
        let proj = helio_core::depth::perspective(0.75, WIDTH as f32 / HEIGHT as f32, 0.1);
        let data = GpuCameraUniforms::new(view, proj, eye, 0.1, 100.0, 0, [0.0; 2], proj);
        let buffer = |label: &str, bytes: &[u8], usage: wgpu::BufferUsages| {
            use wgpu::util::DeviceExt;
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(label),
                contents: bytes,
                usage,
            })
        };
        let camera = buffer(
            "camera",
            bytemuck::cast_slice(&[data; 2]),
            wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::UNIFORM
                | wgpu::BufferUsages::COPY_DST,
        );
        let storage = wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_SRC
            | wgpu::BufferUsages::COPY_DST;
        let rows = buffer("rows", bytemuck::cast_slice(rows), storage);
        let obstacles = (!obstacles.is_empty())
            .then(|| buffer("obstacles", bytemuck::cast_slice(obstacles), storage));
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
        graph.add_pass(Box::new(Sky::new()));
        if let Some(light) = light.air {
            graph.add_pass(Box::new(EvenAirLight::new(&device, &queue, light)));
        }
        if light.atmosphere {
            graph.add_pass(Box::new(Atmosphere::new(&device)));
        }
        let lights = light.white_sun.map(|toward| {
            let sun = GpuLight {
                light_type: LightType::Directional as u32,
                direction_outer: (-toward.normalize()).extend(0.0).to_array(),
                color_intensity: [1.0, 1.0, 1.0, 10.0],
                shadow_index: u32::MAX,
                ..Default::default()
            };
            buffer("lights", bytemuck::bytes_of(&sun), storage)
        });
        let mut density = NeuralFluidsDensityPass::new(&device, settings);
        let sun = light.sun.map(|toward| {
            let sun = Sun::new(&device, toward);
            let maps = sun.maps.clone();
            graph.add_pass(Box::new(sun));
            maps
        });
        if let Some(maps) = &sun {
            density = density.casting(&device, maps.clone());
        }
        let density = Shared::new(density);
        let march = Shared::new(NeuralFluidsPass::new(&device, settings, false));
        let (density_handle, fluids) = (density.pass.clone(), march.pass.clone());
        graph.add_pass(Box::new(density));
        let hits = (!light.rays.is_empty()).then(|| {
            let rays = Rays::new(&device, &queue, &light.rays);
            let tracer = NeuralFluidsRaysPass::new(&device, &rays.stream, TracerId(1));
            let hits = rays.buffers.hits.clone();
            graph.add_pass(Box::new(rays));
            graph.add_pass(Box::new(tracer));
            hits
        });
        graph.add_pass(Box::new(march));
        let media = Media {
            layers: vec![LayerRows {
                rows: &[NEURAL_FLUIDS_VOLUMES],
                in_scene_colour: false,
            }],
            ..Default::default()
        };
        graph.add_pass(Box::new(
            helio_pass_media_composite::MediaCompositePass::new(&device, FORMAT, media),
        ));
        graph.add_pass(Box::new(ReadHdr::new(pipeline, output.clone())));
        graph.lock(WIDTH, HEIGHT);
        let texture = |format: wgpu::TextureFormat, usage: wgpu::TextureUsages| {
            device
                .create_texture(&wgpu::TextureDescriptor {
                    label: None,
                    size: wgpu::Extent3d {
                        width: WIDTH,
                        height: HEIGHT,
                        depth_or_array_layers: 1,
                    },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format,
                    usage,
                    view_formats: &[],
                    texture_binding_view_dimension: None,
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
        Harness {
            device,
            queue,
            scene,
            graph,
            fluids,
            density: density_handle,
            target,
            depth,
            output,
            rows,
            lights,
            obstacles,
            obstacles_generation: 1,
            sun,
            hits,
            time: 0.0,
        }
    }

    /// New obstacle rows (as many as the harness was made with), as the join
    /// writes them: in place, a new content generation.
    fn set_obstacles(&mut self, rows: &[PlacedCollider]) {
        let buffer = self.obstacles.as_ref().expect("made with obstacles");
        assert_eq!(buffer.size() as usize, std::mem::size_of_val(rows));
        self.queue
            .write_buffer(buffer, 0, bytemuck::cast_slice(rows));
        self.obstacles_generation += 1;
    }

    /// A solver buffer of row 0 (`helio_pass_neural_fluids::sim::VolumeFields`).
    fn read<T: bytemuck::Pod>(&self, buffer: &wgpu::Buffer) -> Vec<T> {
        let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: buffer.size(),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut enc = self.device.create_command_encoder(&Default::default());
        enc.copy_buffer_to_buffer(buffer, 0, &staging, 0, buffer.size());
        self.queue.submit([enc.finish()]);
        bytemuck::pod_collect_to_vec(&map(&self.device, &staging))
    }

    /// Row 0's collider count, per-cell labels, per-cell collider record and
    /// face velocities.
    fn walls(&self) -> Walls {
        let density = self.density();
        let f = density.simulations().fields(0).expect("a live solver");
        let records: Vec<[f32; 4]> = self.read(f.colliders);
        Walls {
            dims: f.dims.map(|d| d as usize),
            dx: f.dx,
            count: records[0][0] as u32,
            labels: self.read(f.labels),
            solid: self.read(f.solid),
            velocity: f.velocity.map(|b| self.read(b)),
        }
    }

    /// One frame of `dt` seconds of the scene's clock.
    fn frame(&mut self, dt: f32) {
        let mut handles = vec![(
            NEURAL_FLUIDS_VOLUME_ROWS.key(),
            BufferHandle {
                buffer: self.rows.clone(),
                epoch: 1,
                row_bytes: std::mem::size_of::<NeuralFluidsVolumeRow>() as u64,
                content_generation: 1,
            },
        )];
        if let Some(lights) = &self.lights {
            handles.push((
                SCENE_LIGHTS.key(),
                BufferHandle {
                    buffer: lights.clone(),
                    epoch: 1,
                    row_bytes: std::mem::size_of::<GpuLight>() as u64,
                    content_generation: 1,
                },
            ));
        }
        if let Some(o) = &self.obstacles {
            handles.push((
                NEURAL_FLUIDS_OBSTACLE_ROWS.key(),
                BufferHandle {
                    buffer: o.clone(),
                    epoch: 1,
                    row_bytes: std::mem::size_of::<PlacedCollider>() as u64,
                    content_generation: self.obstacles_generation,
                },
            ));
        }
        self.scene.projection = SceneBufferProjection::from_handles(handles);
        self.time += dt;
        self.graph.set_frame_clock(self.time, dt);
        self.graph.set_delta_time(dt);
        self.scene.frame += 1;
        self.graph
            .execute(&self.scene, &self.target, &self.depth)
            .expect("frame");
        // The host's poll: readbacks and compiles land between frames.
        let _ = self.device.poll(wgpu::PollType::Poll);
    }

    fn pass(&self) -> MutexGuard<'_, NeuralFluidsPass> {
        self.fluids.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn density(&self) -> MutexGuard<'_, NeuralFluidsDensityPass> {
        self.density.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Frames of no time until the rows' shapes are loaded and marched.
    fn load_shapes(&mut self) {
        let started = std::time::Instant::now();
        while self.pass().is_quiet() {
            assert!(started.elapsed().as_secs() < 300, "the shape never came");
            self.frame(0.0);
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
    }

    /// Frames of no time until the solver for row 0 is live and its band
    /// written (kernels compile off the frame, the rows arrive by readback).
    fn warm_up(&mut self) {
        let started = std::time::Instant::now();
        loop {
            let ready = {
                let density = self.density();
                density.simulations().is_live(0) && !density.simulations().compiling()
            };
            if ready {
                break;
            }
            assert!(
                started.elapsed().as_secs() < 300,
                "the solver never went live"
            );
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

    /// The frame's colours, row by row.
    fn image(&self) -> Vec<[f32; 4]> {
        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
        self.read(&self.output)
    }

    /// What the media let through of the sun to `points` (world), by both
    /// cascades, the near one alone and the far one alone.
    fn sunlight(&self, points: &[Vec3]) -> Vec<[f32; 4]> {
        use wgpu::util::DeviceExt;
        let maps = self.sun.as_ref().expect("made with a sun");
        let eye = Vec3::from_slice(&self.scene.data.position_near[..3]);
        let points: Vec<[f32; 4]> = points
            .iter()
            .map(|&p| (p - eye).extend(0.0).to_array())
            .collect();
        let points = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: None,
                contents: bytemuck::cast_slice(&points),
                usage: wgpu::BufferUsages::STORAGE,
            });
        let out = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: points.size(),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let module = helio_core::shader::module_with(
            &self.device,
            "probe",
            PROBE_SHADER,
            &[sun_transmittance::SNIPPET],
        );
        let pipeline = self
            .device
            .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("probe"),
                layout: None,
                module: &module,
                entry_point: Some("main"),
                compilation_options: Default::default(),
                cache: None,
            });
        let entry = |binding, resource| wgpu::BindGroupEntry { binding, resource };
        let group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[
                entry(0, wgpu::BindingResource::TextureView(&maps.map)),
                entry(1, maps.frame.as_entire_binding()),
                entry(2, points.as_entire_binding()),
                entry(3, out.as_entire_binding()),
            ],
        });
        let mut enc = self.device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &group, &[]);
            pass.dispatch_workgroups((points.size() / 16) as u32, 1, 1);
        }
        self.queue.submit([enc.finish()]);
        self.read(&out)
    }

    /// The band of row 0: `SIDE^3` densities, x fastest.
    fn band(&self) -> Vec<f32> {
        let density = self.density();
        let texture = density.sim_density().expect("a band");
        let bytes_per_row = (SIDE * 8).next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
        let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: (bytes_per_row * SIDE * SIDE) as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut enc = self.device.create_command_encoder(&Default::default());
        enc.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &staging,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(bytes_per_row),
                    rows_per_image: Some(SIDE),
                },
            },
            wgpu::Extent3d {
                width: SIDE,
                height: SIDE,
                depth_or_array_layers: SIDE,
            },
        );
        self.queue.submit([enc.finish()]);
        let data = map(&self.device, &staging);
        // Each row is padded to the copy alignment; keep the first SIDE texels.
        data.chunks_exact(bytes_per_row as usize)
            .flat_map(|row| {
                let halves: &[u16] = bytemuck::cast_slice(&row[..(SIDE * 8) as usize]);
                halves
                    .iter()
                    .step_by(4)
                    .map(|&h| f16_to_f32(h))
                    .collect::<Vec<_>>()
            })
            .collect()
    }

    // The frame goes to the target directory's scratch, not a project: the
    // disk directly.
    #[expect(clippy::disallowed_methods)]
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
        encoder
            .write_header()
            .unwrap()
            .write_image_data(&rgb)
            .unwrap();
        println!("frame: {}", path.display());
        path
    }
}

/// `<target dir>/tmp/neural_fluids`: the shared target's scratch, never the
/// source tree.
#[expect(clippy::disallowed_methods)] // the target directory, not a project
fn scratch() -> std::path::PathBuf {
    // CARGO_TARGET_TMPDIR is the target directory's `tmp` for integration tests.
    let dir = std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join("neural_fluids");
    std::fs::create_dir_all(&dir).expect("scratch dir");
    dir
}

fn map(device: &wgpu::Device, buffer: &wgpu::Buffer) -> Vec<u8> {
    let (tx, rx) = std::sync::mpsc::channel();
    buffer
        .slice(..)
        .map_async(wgpu::MapMode::Read, move |r| tx.send(r).unwrap());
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
        31 => {
            if frac == 0.0 {
                sign * f32::INFINITY
            } else {
                f32::NAN
            }
        }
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
        let rows = [volume(
            centre,
            half,
            SIMULATED_SHAPE_KEY,
            gas(density, emitter_y),
        )];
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
        println!(
            "{name}: the solver holds {:.1} MB at {SIDE}^3",
            h.density().simulations().bytes() as f64 / (1u64 << 20) as f64
        );
        println!(
            "{name}: (mass, centre height) every 30 frames: {trace:?}; emitter at {}",
            band_height(emitter_y)
        );
        let (mass, height) = *trace.last().unwrap();
        assert!(mass > 10.0, "{name}: the emitter put gas in ({mass})");
        assert!(trace.iter().all(|(m, _)| m.is_finite()));
        heights.push((height, band_height(emitter_y)));
    }
    let (light, light_emitter) = heights[0];
    let (heavy, heavy_emitter) = heights[1];
    assert!(
        light > light_emitter + 0.1,
        "the light gas rose from its emitter: {light} vs {light_emitter}"
    );
    assert!(
        heavy < heavy_emitter - 0.1,
        "the heavy gas sank from its emitter: {heavy} vs {heavy_emitter}"
    );
}

/// A device that binds fewer storage buffers than the solver needs draws its
/// frames without an error: simulated and liquid volumes hold no medium.
#[test]
fn a_device_that_binds_too_few_storage_buffers_holds_no_medium() {
    let Some((device, queue)) = gpu_binding(Some(8)) else {
        eprintln!("no GPU adapter: skipped");
        return;
    };
    assert_eq!(device.limits().max_storage_buffers_per_shader_stage, 8);
    let centre = Vec3::new(0.0, 1.0, 0.0);
    let rows = [
        volume(centre, Vec3::ONE, SIMULATED_SHAPE_KEY, gas(0.4, -0.6)),
        volume(centre, Vec3::ONE, LIQUID_SHAPE_KEY, pool(0.5)),
    ];
    let mut h = Harness::new(device.clone(), queue.clone(), &rows, &[]);
    for _ in 0..30 {
        h.frame(1.0 / 60.0);
    }
    let _ = device.poll(wgpu::PollType::wait_indefinitely());
    let density = h.density();
    assert!(density.sim_density().is_none(), "a band was made");
    assert_eq!(density.simulations().bytes(), 0);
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
    for (name, obstacles) in [
        ("liquid_pool", vec![]),
        ("liquid_pool_collider", vec![sphere(ball_centre, 0.3)]),
    ] {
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
        println!(
            "{name}: (mass, centre height): {trace:?}; mean density in the ball's core {ball:.3}"
        );
        assert!(
            start_mass > 1000.0,
            "{name}: the fill arrived ({start_mass})"
        );
        assert!(
            (mass - start_mass).abs() / start_mass < 0.1,
            "{name}: the liquid kept its mass within 10 %: {start_mass} -> {mass}"
        );
        assert!(
            height < 0.35,
            "{name}: the liquid stays at the bottom (centre at {height})"
        );
        inside.push(ball);
    }
    let (open, blocked) = (inside[0], inside[1]);
    assert!(
        open > 0.5,
        "without the collider the ball's place is liquid ({open})"
    );
    assert!(
        blocked < 0.2 * open,
        "the collider keeps the liquid out ({blocked} vs {open})"
    );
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
    if mass > 0.0 {
        moment / mass
    } else {
        0.0
    }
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
    assert!(
        (start.0 - 0.5).abs() < 0.05,
        "the column stands the box's full height at the start ({})",
        start.0
    );
    assert!(
        end.0 < 0.35,
        "the column fell along the box's own -x, the frame's down ({})",
        end.0
    );
    assert!(
        end.1 > start.1 + 0.1,
        "and spread along its own y ({} -> {})",
        start.1,
        end.1
    );
}

/// The box every collider test simulates: 2 m, centred a metre up.
const CENTRE: Vec3 = Vec3::new(0.0, 1.0, 0.0);

/// A gas at rest as dense as its surroundings (nothing moves unless a
/// collider moves it), filled over the whole box.
fn still_gas() -> NeuralFluidsSimRow {
    NeuralFluidsSimRow {
        medium: [1.2, 0.0, 0.0, 0.0],
        emitter: [0.0; 4],
        emitter_velocity: [0.0; 4],
        domain: [1.0, 0.0, 0.0, 0.0],
    }
}

fn settle(h: &Harness) {
    let _ = h.device.poll(wgpu::PollType::wait_indefinitely());
}

#[test]
fn a_sphere_displaces_the_gas_and_its_removal_frees_the_cells() {
    let Some((device, queue)) = gpu() else {
        eprintln!("no GPU adapter: skipped");
        return;
    };
    let ball = sphere(Vec3::new(0.0, 1.1, 0.0), 0.35);
    let rows = [volume(
        CENTRE,
        Vec3::ONE,
        SIMULATED_SHAPE_KEY,
        gas(0.4, -0.7),
    )];
    let mut h = Harness::new(device, queue, &rows, &[ball]);
    h.warm_up();
    for _ in 0..120 {
        h.frame(1.0 / 60.0);
    }
    settle(&h);
    h.save_png("gas_sphere_collider");
    let band = h.band();
    let inside = mean_in_ball(&band, Vec3::new(0.5, 0.55, 0.5), 0.13);
    let below = mean_in_ball(&band, Vec3::new(0.5, 0.3, 0.5), 0.06);
    let walls = h.walls();
    let expected = 4.0 / 3.0 * std::f32::consts::PI * 0.35f32.powi(3) / walls.dx.powi(3);
    println!("sphere in a plume: density inside {inside:.4}, below {below:.3}; {} solid cells (volume {expected:.0})", walls.solids());
    assert_eq!(walls.count, 1);
    assert!((walls.solids() as f32 / expected - 1.0).abs() < 0.05);
    assert!(inside < 1e-3 && below > 0.1, "{inside} {below}");
    // Nothing changed since the first step: one gather served every step.
    assert_eq!(
        h.density().simulations().fields(0).unwrap().gathers,
        1,
        "a still scene gathers once"
    );

    h.set_obstacles(&[PlacedCollider::default()]);
    h.frame(1.0 / 60.0);
    settle(&h);
    let walls = h.walls();
    assert_eq!(
        (walls.count, walls.solids()),
        (0, 0),
        "the removed row's cells are free"
    );
    assert_eq!(h.density().simulations().fields(0).unwrap().gathers, 2);
    // Free cells take the gas in again.
    for _ in 0..60 {
        h.frame(1.0 / 60.0);
    }
    settle(&h);
    let refilled = mean_in_ball(&h.band(), Vec3::new(0.5, 0.55, 0.5), 0.13);
    println!("after its removal the ball's place holds {refilled:.3}");
    assert!(refilled > 0.05, "{refilled}");
}

/// The wall velocity is the row's, which is what the centre moved per second
/// (what the solvers used before the rows carried a velocity), and the medium
/// goes with it.
#[test]
fn a_moving_sphere_pushes_the_medium_at_its_own_velocity() {
    let Some((device, queue)) = gpu() else {
        eprintln!("no GPU adapter: skipped");
        return;
    };
    let velocity = Vec3::new(0.9, 0.0, 0.0);
    let dt = 1.0 / 60.0;
    let at = |k: usize| {
        let mut c = sphere(Vec3::new(-0.4, 1.0, 0.0) + velocity * (k as f32 * dt), 0.25);
        c.linear_velocity = [velocity.x, velocity.y, velocity.z, 0.0];
        c
    };
    let rows = [volume(CENTRE, Vec3::ONE, SIMULATED_SHAPE_KEY, still_gas())];
    let mut h = Harness::new(device, queue, &rows, &[at(0)]);
    h.warm_up();
    let frames = 30;
    for k in 1..=frames {
        h.set_obstacles(&[at(k)]);
        h.frame(dt);
    }
    settle(&h);
    h.save_png("gas_moving_collider");
    let walls = h.walls();
    let (now, last) = (
        Vec3::from_slice(&at(frames).centre),
        Vec3::from_slice(&at(frames - 1).centre),
    );
    let centre_delta = (now - last) / dt;
    let faces = walls.wall_faces(0);
    let worst = faces
        .iter()
        .map(|(_, v)| (v - centre_delta.x).abs())
        .fold(0.0, f32::max);
    // Grid metres: the box's low corner is (-1, 0, -1).
    let c = now - Vec3::new(-1.0, 0.0, -1.0);
    let ahead = walls.medium(0, c + Vec3::new(0.33, 0.0, 0.0), 0.08);
    let behind = walls.medium(0, c - Vec3::new(0.33, 0.0, 0.0), 0.08);
    println!("moving sphere: {} x faces, worst difference from the centre delta's {:.3} m/s: {worst:.2e}; medium ahead {ahead:.3}, behind {behind:.3}", faces.len(), centre_delta.x);
    assert!(faces.len() > 50 && worst < 1e-3, "{worst}");
    assert!(
        ahead > 0.3 && behind > 0.2,
        "the medium is pushed ahead and drawn in behind ({ahead}, {behind})"
    );
    let gathers = h.density().simulations().fields(0).unwrap().gathers;
    assert!(
        gathers <= frames as u64 + 1,
        "at most one gather per changed frame ({gathers})"
    );
}

/// A capsule spinning about a frame axis inside a box turned a quarter turn:
/// the walls carry ω × r in the box's own axes, and the medium turns with it.
#[test]
fn a_spinning_capsule_drags_the_medium_in_a_turned_box() {
    let Some((device, queue)) = gpu() else {
        eprintln!("no GPU adapter: skipped");
        return;
    };
    let omega = Vec3::new(0.0, 0.0, 2.0);
    // Along the frame's x, spinning about its z: the +x end moves up.
    let mut capsule = sphere(CENTRE, 0.12);
    capsule.kind = shape::CAPSULE;
    capsule.axis = helio_frame_api::collision::axis::X;
    capsule.dims = [0.12, 1.0, 0.0, 0.0];
    capsule.angular_velocity = [omega.x, omega.y, omega.z, 0.0];
    // The box's own axes in the frame: x is the frame's y, y its -x.
    let axes = [Vec3::Y, -Vec3::X, Vec3::Z];
    let mut row = volume(CENTRE, Vec3::ONE, SIMULATED_SHAPE_KEY, still_gas());
    for (i, a) in axes.iter().enumerate() {
        row.inv[i] = [a.x, a.y, a.z, -a.dot(CENTRE)];
    }
    let grid = |v: Vec3| Vec3::new(axes[0].dot(v), axes[1].dot(v), axes[2].dot(v));
    let mut h = Harness::new(device, queue, &[row], &[capsule]);
    h.warm_up();
    for _ in 0..4 {
        h.frame(1.0 / 60.0);
    }
    settle(&h);
    let walls = h.walls();
    let (w, c) = (grid(omega), Vec3::ONE);
    let mut worst = 0.0f32;
    let mut largest = 0.0f32;
    for axis in 0..3 {
        for (p, v) in walls.wall_faces(axis) {
            let want = w.cross(p - c)[axis];
            worst = worst.max((v - want).abs());
            largest = largest.max(want.abs());
        }
    }
    // The frame's up is the box's own x; the frame's +x end is at its own -y.
    let end = grid(Vec3::new(0.45, 0.0, 0.0));
    let (right, left) = (
        walls.medium(0, c + end, 0.25),
        walls.medium(0, c - end, 0.25),
    );
    println!("spinning capsule in a turned box: worst |v - ω×r| {worst:.2e} (largest wall speed {largest:.2}); medium up at the +x end {right:+.3}, at the -x end {left:+.3}");
    assert!(largest > 0.8 && worst < 1e-3, "{worst}");
    assert!(
        right > 0.05 && left < -0.05,
        "the medium turns with the capsule ({right}, {left})"
    );
    assert!((right + left).abs() < 0.15 * (right - left));
}

/// Small spheres on a lattice inside the box, `n` of them.
fn lattice(n: usize) -> Vec<PlacedCollider> {
    (0..n)
        .map(|i| {
            let p = Vec3::new((i % 8) as f32, ((i / 8) % 8) as f32, (i / 64) as f32);
            sphere(
                Vec3::new(-0.875, 0.125, -0.875) + p * Vec3::new(0.25, 0.25, 0.25),
                0.07,
            )
        })
        .collect()
}

/// More rows than the old 16 all act; past the table's capacity the first
/// rows win; the rows outside the box take no place.
#[test]
fn every_collider_in_the_box_acts_up_to_the_capacity_in_row_order() {
    let Some((device, queue)) = gpu() else {
        eprintln!("no GPU adapter: skipped");
        return;
    };
    let capacity = helio_pass_neural_fluids::sim::SIM_COLLIDERS as usize;
    for n in [40usize, 300] {
        let inside = lattice(n);
        // An outside row before each inside one, so the kept rows are spread
        // over several passes of the gather's workgroup.
        let mut rows = Vec::new();
        for c in &inside {
            rows.push(sphere(Vec3::new(50.0, 0.0, 0.0), 1.0));
            rows.push(*c);
        }
        let volumes = [volume(CENTRE, Vec3::ONE, SIMULATED_SHAPE_KEY, still_gas())];
        let mut h = Harness::new(device.clone(), queue.clone(), &volumes, &rows);
        h.warm_up();
        h.frame(1.0 / 60.0);
        settle(&h);
        let walls = h.walls();
        let kept = n.min(capacity);
        for (i, c) in inside.iter().enumerate() {
            let p = (Vec3::from_slice(&c.centre) - Vec3::new(-1.0, 0.0, -1.0)) / walls.dx;
            let id = walls.solid[walls.cell([p.x as usize, p.y as usize, p.z as usize])];
            let want = if i < kept { i as u32 + 1 } else { 0 };
            assert_eq!(id, want, "{n} colliders: the cell at collider {i}'s centre");
        }
        println!(
            "{n} colliders in the box ({} rows): {} kept, {} solid cells",
            rows.len(),
            walls.count,
            walls.solids()
        );
        assert_eq!(walls.count as usize, kept);
    }
}

/// A collider outside the box changes nothing, bit for bit; and two runs of
/// the same moving scene are identical.
#[test]
fn a_collider_outside_adds_nothing_and_runs_are_identical() {
    let Some((device, queue)) = gpu() else {
        eprintln!("no GPU adapter: skipped");
        return;
    };
    let volumes = [volume(
        CENTRE,
        Vec3::ONE,
        SIMULATED_SHAPE_KEY,
        gas(0.4, -0.6),
    )];
    let run = |rows: &dyn Fn(usize) -> Vec<PlacedCollider>| {
        let mut h = Harness::new(device.clone(), queue.clone(), &volumes, &rows(0));
        h.warm_up();
        for k in 1..=20 {
            if !rows(k).is_empty() {
                h.set_obstacles(&rows(k));
            }
            h.frame(1.0 / 60.0);
        }
        settle(&h);
        (h.walls(), h.band())
    };
    let (none, none_band) = run(&|_| Vec::new());
    let (far, far_band) = run(&|k| vec![sphere(Vec3::new(3.0 + k as f32 * 0.01, 1.0, 0.0), 0.5)]);
    assert_eq!((none.count, far.count, far.solids()), (0, 0, 0));
    assert!(
        none.velocity == far.velocity && none_band == far_band,
        "a collider outside the box adds nothing"
    );
    let moving = |k: usize| {
        (0..20)
            .map(|i| {
                let a = i as f32 * 0.7 + k as f32 * 0.02;
                let mut c = sphere(
                    CENTRE + Vec3::new(a.cos(), (i as f32 * 0.31).sin(), a.sin()) * 0.6,
                    0.1,
                );
                c.linear_velocity = [-a.sin() * 0.72, 0.0, a.cos() * 0.72, 0.0];
                c
            })
            .collect::<Vec<_>>()
    };
    let (a, a_band) = run(&moving);
    let (b, b_band) = run(&moving);
    println!(
        "20 moving colliders, two runs: {} solid cells each",
        a.solids()
    );
    assert_eq!(a.count, 20);
    assert!(
        a.labels == b.labels && a.solid == b.solid && a.velocity == b.velocity && a_band == b_band,
        "two runs are identical"
    );
}

/// The frame of a still puff of `albedo` that hides what is behind it and
/// glows with nothing, in air that holds the light `light`.
fn puff(albedo: f32, light: [f32; 3]) -> Option<Vec<[f32; 4]>> {
    let (device, queue) = gpu()?;
    let shape = helio_pass_neural_fluids::shapes::register(
        helio_pass_neural_fluids::shapes::ShapeSource::Preset {
            kind: helio_pass_neural_fluids::presets::VolumeKind::Blobs,
            seed: 0,
        },
    );
    let row = NeuralFluidsVolumeRow {
        density: 12.0,
        albedo: [albedo, albedo, albedo, 1.0],
        emission: [0.0; 4],
        ..volume(Vec3::Y, Vec3::ONE, shape, Default::default())
    };
    let mut h = Harness::lit(
        device,
        queue,
        &[row],
        &[],
        Light {
            air: Some(light),
            ..Default::default()
        },
    );
    h.load_shapes();
    // The march's jitter averaged over the frames.
    for _ in 0..12 {
        h.frame(0.0);
    }
    h.save_png(&format!("puff_{albedo}"));
    Some(h.image())
}

/// The white furnace: smoke that absorbs nothing, in air that holds the same
/// light from all sides, looks like that light as far as it hides what is
/// behind it. Smoke that absorbs all of it stays black, and grey smoke lies
/// between, darker than its albedo of that light where it is deep.
#[test]
fn smoke_under_an_even_light_looks_like_that_light() {
    const LIGHT: [f32; 3] = [0.5, 1.0, 2.0];
    let Some(black) = puff(0.0, LIGHT) else {
        return;
    };
    let [white, grey] = [1.0, 0.5].map(|albedo| puff(albedo, LIGHT).expect("a device"));
    // Black smoke shows what comes through it alone; the corner lies beside it.
    let behind = black[0];
    let (mut hidden, mut deep) = (0, 0.0_f32);
    for ((black, white), grey) in black.iter().zip(&white).zip(&grey) {
        let through = black[0] / behind[0];
        for c in 0..3 {
            let want = LIGHT[c] * (1.0 - through);
            let seen = white[c] - black[c];
            assert!(
                (seen - want).abs() < 0.03 * LIGHT[c],
                "channel {c}: {seen}, want {want} ({through} shows through)"
            );
        }
        if through < 0.02 {
            hidden += 1;
            deep += (grey[1] - black[1]) / LIGHT[1];
        }
    }
    assert!(hidden > 2000, "{hidden} pixels of smoke");
    let deep = deep / hidden as f32;
    assert!(
        (0.1..0.45).contains(&deep),
        "grey smoke shows {deep} of the light"
    );
}

/// The shape whose density is 1 everywhere, as a `.vol` file read from here.
fn even_shape() -> u32 {
    use helio_pass_neural_fluids::shapes::{register, ShapeFiles, ShapeSource};
    fn read(_: &std::path::Path) -> Result<Vec<u8>, String> {
        const SIDE: u32 = 16;
        let size = u64::from(SIDE).pow(3);
        let mut file = b"NVVOL001".to_vec();
        file.extend([1u32, 1].iter().flat_map(|v| v.to_le_bytes()));
        file.resize(32 + 32, 0);
        file.extend([SIDE; 3].iter().flat_map(|v| v.to_le_bytes()));
        file.extend([96u64, size].iter().flat_map(|v| v.to_le_bytes()));
        file.resize(96, 0);
        file.resize(96 + size as usize, 255);
        Ok(file)
    }
    register(ShapeSource::File {
        path: "even.vol".into(),
        index: 0,
        files: ShapeFiles {
            read,
            modified: |_| None,
        },
    })
}

/// A harness of `rows` under the sun from `toward`, their shapes loaded.
fn under_the_sun(rows: &[NeuralFluidsVolumeRow], toward: Vec3) -> Option<Harness> {
    let (device, queue) = gpu()?;
    let light = Light {
        sun: Some(toward),
        ..Default::default()
    };
    let mut h = Harness::lit(device, queue, rows, &[], light);
    h.load_shapes();
    h.frame(0.0);
    Some(h)
}

/// The shadow of two boxes of even smoke, one above the other: below both the
/// sun has lost what each takes, inside one what lies above the point, and
/// above and beside them nothing.
#[test]
fn smoke_takes_the_sun_from_what_lies_behind_it() {
    const DENSITY: f32 = 0.4;
    // The sun straight over the boxes' axis, itself aslant.
    let toward = Vec3::new(0.6, 0.8, 0.0);
    let (upper, lower) = (toward * 6.0, Vec3::ZERO);
    let shape = even_shape();
    let rows = [upper, lower].map(|centre| {
        let mut row = volume(centre, Vec3::ONE, shape, Default::default());
        row.density = DENSITY;
        // Turned to the sun, so the light runs 2 m through each.
        for (i, axis) in [Vec3::new(0.8, -0.6, 0.0), toward, Vec3::Z]
            .into_iter()
            .enumerate()
        {
            row.inv[i] = axis.extend(-axis.dot(centre)).to_array();
        }
        row
    });
    let Some(h) = under_the_sun(&rows, toward) else {
        return;
    };
    let across = Vec3::new(0.8, -0.6, 0.0);
    let one = (-2.0 * DENSITY).exp();
    let cases = [
        ("above both", toward * 9.0, 1.0),
        ("at the upper box's lit face", upper + toward, 1.0),
        ("under both", toward * -3.0, one * one),
        ("far under both", toward * -12.0, one * one),
        ("beside", toward * -3.0 + across * 2.0, 1.0),
        ("beside the other way", toward * -3.0 + Vec3::Z * 2.0, 1.0),
    ];
    let seen = h.sunlight(&cases.map(|(_, p, _)| p));
    for ((name, _, want), seen) in cases.iter().zip(&seen) {
        println!("{name}: {seen:?}, want {want}");
    }
    for ((name, _, want), seen) in cases.iter().zip(&seen) {
        // The map's half floats hold a depth to 1 part in 2048.
        for (cascade, seen) in ["both", "near", "far"].iter().zip(seen) {
            assert!(
                (seen - want).abs() < 0.002,
                "{name}, {cascade}: {seen}, want {want}"
            );
        }
    }
}

/// A box of smoke alone: the light falls evenly on its way through it, and
/// nothing is lost before it.
#[test]
fn the_sun_fades_along_its_way_through_smoke() {
    let mut row = volume(Vec3::Y, Vec3::ONE, even_shape(), Default::default());
    row.density = 1.0;
    let Some(h) = under_the_sun(&[row], Vec3::Y) else {
        return;
    };
    let depths = [0.0, 0.5, 1.0, 1.5, 2.0];
    let seen = h.sunlight(&depths.map(|d| Vec3::Y * (2.0 - d)));
    println!("{seen:?}");
    for (depth, seen) in depths.iter().zip(&seen) {
        let want = (-depth).exp();
        assert!(
            (seen[0] - want).abs() < 0.005,
            "{depth} m in: {}, want {want}",
            seen[0]
        );
    }
}

/// What a white sun adds to the image of a box of smoke, the network's
/// scattering included, is what the atmosphere leaves of it: without one the
/// sun's own white, with one its colour.
#[test]
fn smoke_takes_the_colour_the_air_leaves_of_the_sun() {
    let toward = Vec3::new(0.0, 0.3, (1.0_f32 - 0.09).sqrt());
    let mut row = volume(Vec3::Y, Vec3::ONE, even_shape(), Default::default());
    row.density = 1.0;
    row.albedo = [0.9, 0.9, 0.9, 1.0];
    let middle = |light: Light| {
        let (device, queue) = gpu()?;
        let mut h = Harness::lit(device, queue, &[row], &[], light);
        h.load_shapes();
        h.frame(0.0);
        let [r, g, b, _] = h.image()[((HEIGHT / 2) * WIDTH + WIDTH / 2) as usize];
        Some(Vec3::new(r, g, b))
    };
    let Some(unlit) = middle(Light::default()) else {
        return;
    };
    let lit = |atmosphere| {
        let light = Light {
            white_sun: Some(toward),
            atmosphere,
            ..Default::default()
        };
        middle(light).expect("a device") - unlit
    };
    let (bare, through_air) = (lit(false), lit(true));
    let left = Vec3::from_array(Atmosphere::leaves(toward.y));
    println!("the sun adds {bare}, through the air {through_air}; the air leaves {left}");
    assert!(bare.min_element() > 0.1, "the sun lights the smoke: {bare}");
    // Half floats, read as the difference of two images.
    assert!(
        (bare / bare.x - Vec3::ONE).abs().max_element() < 0.01,
        "a white sun: {bare}"
    );
    assert!(
        left.x / left.z > 2.0,
        "the sun this tests is a warm one: {left}"
    );
    assert!(
        (through_air / bare / left - Vec3::ONE).abs().max_element() < 0.02,
        "{through_air} of {bare}, the air leaves {left}"
    );
}

/// The volumes as rays meet them: as many get through as the march's image
/// shows of what lies behind, where the shape is thin, dense and broken, and
/// where two volumes overlap.
#[test]
fn rays_get_through_smoke_as_the_image_shows() {
    use helio_pass_neural_fluids::{presets::VolumeKind, shapes};
    let Some((device, queue)) = gpu() else {
        return;
    };
    let shape = shapes::register(shapes::ShapeSource::Preset {
        kind: VolumeKind::Blobs,
        seed: 0,
    });
    let black = |centre, half, density| NeuralFluidsVolumeRow {
        density,
        albedo: [0.0, 0.0, 0.0, 1.0],
        emission: [0.0; 4],
        ..volume(centre, half, shape, Default::default())
    };
    let rows = [
        black(Vec3::new(-0.3, 1.0, 0.0), Vec3::ONE, 2.5),
        black(Vec3::new(0.5, 1.1, -0.4), Vec3::new(1.0, 0.8, 1.2), 1.5),
    ];
    // A coarse grid of the image's pixels, many rays each, spread over it.
    const STEP: u32 = 12;
    const EACH: u32 = 4096;
    let eye = Vec3::new(0.0, 1.0, 4.6);
    let tan = (0.75_f32 * 0.5).tan();
    let pixels: Vec<(u32, u32)> = (0..HEIGHT / STEP)
        .flat_map(|y| (0..WIDTH / STEP).map(move |x| (x * STEP + STEP / 2, y * STEP + STEP / 2)))
        .collect();
    let rays = pixels
        .iter()
        .flat_map(|&(x, y)| {
            (0..EACH).map(move |i| {
                let (u, v) = ((i % 64) as f32 / 64.0, (i / 64) as f32 / 64.0);
                let x = ((x as f32 + u) / WIDTH as f32 * 2.0 - 1.0) * tan * WIDTH as f32
                    / HEIGHT as f32;
                let y = (1.0 - (y as f32 + v) / HEIGHT as f32 * 2.0) * tan;
                let dir = Vec3::new(x, y, -1.0).normalize();
                SceneRay::new(eye.to_array(), 100.0, dir.to_array(), 0)
            })
        })
        .collect();
    let mut h = Harness::lit(
        device,
        queue,
        &rows,
        &[],
        Light {
            rays,
            ..Default::default()
        },
    );
    h.load_shapes();
    for _ in 0..12 {
        h.frame(0.0);
    }
    let image = h.image();
    let hits: Vec<SceneHit> = h.read(h.hits.as_ref().expect("made with rays"));
    let (mut bias, mut crossed) = (0.0_f32, 0);
    for (&(x, y), hits) in pixels.iter().zip(hits.chunks(EACH as usize)) {
        let through = hits.iter().filter(|hit| hit.t <= 0.0).count() as f32 / EACH as f32;
        let shown = image[(y * WIDTH + x) as usize][0] / image[0][0];
        if shown > 0.999 && through == 1.0 {
            continue;
        }
        crossed += 1;
        bias += through - shown;
        // A pixel's own draws: a deviation of at most 0.008; the march's 64
        // steps and its history, the rest.
        assert!(
            (through - shown).abs() < 0.05,
            "pixel {x}, {y}: {through}, shown {shown}"
        );
    }
    let bias = bias / crossed as f32;
    println!("{crossed} pixels of smoke, mean difference {bias}");
    assert!(crossed > 40, "{crossed}");
    assert!(bias.abs() < 0.005, "{bias}");
}
