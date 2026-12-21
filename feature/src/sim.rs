//! The simulated and liquid volumes: the fluid solver (`sim/nf_solver`'s
//! `FluidSystem` for a gas, `sim/nf_liquid`'s FLIP `LiquidSystem` for a
//! liquid) recorded into the frame, and the band of the density texture the
//! march reads.
//!
//! - One solver per simulated volume, by its row's index (its band), at most
//!   [`MAX_SIM_VOLUMES`]: made when the row first asks for it and its kernels
//!   are built, rebuilt when what it was built from changes (the box's size,
//!   the component's simulation authoring, the settings), dropped when the
//!   row stops asking. A volume that would take the simulations past their
//!   memory budget (`simulation_memory`) holds no medium instead.
//! - Kernels compile off the frame ([`Compiling`]): the solver's with the
//!   band's pipeline when a volume first simulates, the liquid's when one is
//!   first a liquid.
//! - Time: a fixed-step accumulator over the scene's clock
//!   (`PrepareContext::time_delta`, so a paused scene stops), at most
//!   `simulation_max_steps` steps per frame. All of a volume's steps of a frame
//!   go into the frame's command stream after one `begin_submit`; nothing waits
//!   on the GPU and nothing is submitted on the side.
//! - Output: the band is written by one compute dispatch from the solver's
//!   per-cell density (a gas's extinction, a liquid's normalised particle
//!   density), resampled to the band's side; only on frames that stepped (or
//!   blend, with `simulation_interpolate`, through `nf_solver::StateBlend`).
//! - Scene: gravity and the placed colliders (`NeuralFluidsObstacleRow`, from
//!   physics) come from the rows the pass reads back without waiting, mapped
//!   into each volume's grid (its own axes, metres from its low corner).

use std::sync::{Arc, OnceLock};

use glam::{Mat3, Vec3};
use helio_core::compile::Compiling;
use helio_core::{CommandRecorder, ComputeCmds};
use nf_core::{ComputeRecorder, Encoder, Gpu};
use nf_liquid as liquid;
use nf_solver as solver;

use crate::{
    NeuralFluidsObstacleRow, NeuralFluidsSettings, NeuralFluidsSimRow, NeuralFluidsVolumeRow,
    LIQUID_SHAPE_KEY, MAX_OBSTACLES, MAX_SIM_VOLUMES, SIMULATED_SHAPE_KEY,
};

/// The band texture's format (the march samples its `r`).
pub const BAND_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
/// Storage buffers one stage of the solvers' kernels binds at most (the
/// liquid's viscosity kernel): a device below it simulates nothing.
pub const REQUIRED_STORAGE_BUFFERS: u32 = 14;
/// Gravity in the frame's axes (y up), metres per second squared.
const GRAVITY: Vec3 = Vec3::new(0.0, -9.81, 0.0);
/// The band's resampling: a gas's density is its extinction (species fraction
/// times the species' extinction, 1 = the volume's `density`); a liquid's is
/// its particle density, 1 where the pool is as dense as seeded.
const GAS_MAX: f32 = 16.0;
const LIQUID_MAX: f32 = 1.0;

/// `BandParams` in `shaders/neural_fluids_band.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct BandParams {
    dims: [u32; 4],
    side: u32,
    mode: u32,
    scale: f32,
    max_value: f32,
}

/// The solver's kernels and the band's pipeline, built off the frame.
struct FluidKernels {
    solver: Arc<solver::kernels::Pipes>,
    band_pipeline: wgpu::ComputePipeline,
    band_layout: wgpu::BindGroupLayout,
}

fn build_fluid_kernels(device: &wgpu::Device) -> FluidKernels {
    let solver = solver::kernels::Pipes::build(device);
    let module = helio_core::shader::module_with(
        device,
        "Neural Fluids Band",
        helio_core::include_wgsl!("../shaders/neural_fluids_band.wgsl"),
        &[],
    );
    let band_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("Neural Fluids Band BGL"),
        entries: &[
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 1,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 2,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::StorageTexture {
                    access: wgpu::StorageTextureAccess::WriteOnly,
                    format: BAND_FORMAT,
                    view_dimension: wgpu::TextureViewDimension::D3,
                },
                count: None,
            },
        ],
    });
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("Neural Fluids Band PL"),
        bind_group_layouts: &[Some(&band_layout)],
        immediate_size: 0,
    });
    let band_pipeline = helio_core::shader::create_compute_pipeline(
        device,
        wgpu::ComputePipelineDescriptor {
            label: Some("Neural Fluids Band"),
            layout: Some(&layout),
            module: &module,
            entry_point: Some("cs_band"),
            compilation_options: Default::default(),
            cache: None,
        },
    );
    FluidKernels {
        solver,
        band_pipeline,
        band_layout,
    }
}

/// The frame's command stream as the solver's [`Encoder`].
struct Stream<'r, 'a>(&'r mut CommandRecorder<'a>);

/// A compute pass of the frame's stream as the solver's [`ComputeRecorder`].
struct StreamPass<'p>(ComputeCmds<'p>);

impl ComputeRecorder for StreamPass<'_> {
    fn set_pipeline(&mut self, pipeline: &wgpu::ComputePipeline) {
        self.0.set_pipeline(pipeline)
    }
    fn set_bind_group(&mut self, index: u32, group: &wgpu::BindGroup, offsets: &[u32]) {
        self.0.set_bind_group(index, group, offsets)
    }
    fn dispatch(&mut self, x: u32, y: u32, z: u32) {
        self.0.dispatch_workgroups(x, y, z)
    }
    fn dispatch_indirect(&mut self, args: &wgpu::Buffer, offset: u64) {
        self.0.dispatch_workgroups_indirect(args, offset)
    }
}

impl Encoder for Stream<'_, '_> {
    type Pass<'p>
        = StreamPass<'p>
    where
        Self: 'p;
    fn begin_compute(&mut self, label: &str) -> StreamPass<'_> {
        StreamPass(self.0.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some(label),
            timestamp_writes: None,
        }))
    }
    fn copy_buffer(
        &mut self,
        src: &wgpu::Buffer,
        src_offset: u64,
        dst: &wgpu::Buffer,
        dst_offset: u64,
        bytes: u64,
    ) {
        self.0
            .copy_buffer_to_buffer(src, src_offset, dst, dst_offset, bytes)
    }
    fn clear_buffer(&mut self, buf: &wgpu::Buffer, offset: u64, size: Option<u64>) {
        self.0.clear_buffer(buf, offset, size)
    }
}

/// Gas or liquid.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    Gas,
    Liquid,
}

impl Kind {
    fn of(row: &NeuralFluidsVolumeRow) -> Option<Kind> {
        match row.shape_key {
            _ if row.enabled == 0 => None,
            SIMULATED_SHAPE_KEY => Some(Kind::Gas),
            LIQUID_SHAPE_KEY => Some(Kind::Liquid),
            _ => None,
        }
    }
}

/// What a solver is built from: any change rebuilds it.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Build {
    kind: Kind,
    dims: [u32; 3],
    dx: f32,
    sim: NeuralFluidsSimRow,
    quality: solver::QualityLevel,
    projection: Option<solver::ProjectionKind>,
    substeps: Option<u32>,
    interpolate: bool,
}

impl Build {
    /// The grid of a box of half extents `half` with `side` cells along its
    /// longest side: cubic cells, at least 8 along each axis.
    fn new(kind: Kind, row: &NeuralFluidsVolumeRow, settings: &NeuralFluidsSettings) -> Build {
        let half = Vec3::from_slice(&row.extent[..3]).max(Vec3::splat(1e-3));
        let side = settings.sim_side.clamp(8, 256);
        let dx = 2.0 * half.max_element() / side as f32;
        let dims = (2.0 * half / dx).round().as_uvec3().max(glam::UVec3::splat(8));
        Build {
            kind,
            dims: dims.to_array(),
            dx,
            sim: row.sim,
            quality: settings.sim_quality,
            projection: settings.sim_projection,
            substeps: settings.sim_substeps,
            interpolate: settings.sim_interpolate,
        }
    }

    fn size(&self) -> Vec3 {
        Vec3::new(self.dims[0] as f32, self.dims[1] as f32, self.dims[2] as f32) * self.dx
    }

    /// A point of the box's `[-1, 1]^3` in grid metres.
    fn box_to_grid(&self, b: Vec3) -> [f32; 3] {
        ((b.clamp(Vec3::splat(-1.0), Vec3::ONE) * 0.5 + 0.5) * self.size()).to_array()
    }

    fn cells(&self) -> usize {
        (self.dims[0] * self.dims[1] * self.dims[2]) as usize
    }
}

/// A volume's box: frame points into its grid (its own axes, metres from its
/// low corner). A rigid map: the row's matrix scales each axis by one over
/// the half extent and the grid scales it back.
#[derive(Clone, Copy, Debug)]
struct GridFrame {
    /// Rows: the box's unit axes in the frame.
    axes: Mat3,
    /// The box's centre in the frame.
    centre: Vec3,
    half: Vec3,
}

impl GridFrame {
    fn of(row: &NeuralFluidsVolumeRow) -> Option<GridFrame> {
        let half = Vec3::from_slice(&row.extent[..3]);
        let (m, t) = affine(&row.inv)?;
        // Row i of the matrix is axis_i / half_i.
        let axes = Mat3::from_cols(
            m.row(0) * half.x,
            m.row(1) * half.y,
            m.row(2) * half.z,
        )
        .transpose();
        let centre = -(m.inverse() * t);
        Some(GridFrame { axes, centre, half })
    }
    fn point(&self, p: Vec3) -> Vec3 {
        self.axes * (p - self.centre) + self.half
    }
    fn vector(&self, v: Vec3) -> Vec3 {
        self.axes * v
    }
}

/// Rows of a 3x4 affine map as a matrix and translation; `None` when singular
/// (an unplaced, zeroed row).
fn affine(inv: &[[f32; 4]; 3]) -> Option<(Mat3, Vec3)> {
    let m = Mat3::from_cols(
        Vec3::new(inv[0][0], inv[1][0], inv[2][0]),
        Vec3::new(inv[0][1], inv[1][1], inv[2][1]),
        Vec3::new(inv[0][2], inv[1][2], inv[2][2]),
    );
    if m.determinant().abs() < 1e-12 {
        return None;
    }
    Some((m, Vec3::new(inv[0][3], inv[1][3], inv[2][3])))
}

/// An obstacle row as a solver collider in `grid`, and its centre there (for
/// its velocity); `None` for an unplaced row. Boxes become the box around the
/// rotated box in the grid's axes; capsules, cylinders and cones the capsule
/// around them (the solver's shapes are spheres, axis-aligned boxes and
/// capsules).
fn collider_in(grid: &GridFrame, row: &NeuralFluidsObstacleRow) -> Option<(solver::Shape, Vec3)> {
    use helio_neural_fog_api::shape;
    let (m, t) = affine(&row.inv)?;
    let to_frame = m.inverse();
    let centre_frame = to_frame * -t;
    let centre = grid.point(centre_frame);
    // The shape's local axes (one local unit each) in the grid.
    let local = [0, 1, 2].map(|i| grid.vector(to_frame.col(i)));
    let scale = local.map(Vec3::length);
    let dims = row.dims;
    let shape = match row.kind {
        shape::BOX => {
            let half: Vec3 = (0..3)
                .map(|i| local[i].abs() * dims[i].max(0.0))
                .fold(Vec3::ZERO, |a, b| a + b);
            solver::Shape::Box {
                center: centre.to_array(),
                half: half.to_array(),
            }
        }
        shape::SPHERE => solver::Shape::Sphere {
            center: centre.to_array(),
            radius: dims[0].max(0.0) * scale[0].max(scale[1]).max(scale[2]),
        },
        _ => {
            // Round shapes run along local axis `dims[2]` (0 X, 1 Y, 2 Z).
            let a = (dims[2].round() as usize).min(2);
            let radius = dims[0].max(0.0)
                * (0..3)
                    .filter(|&i| i != a)
                    .map(|i| scale[i])
                    .fold(0.0f32, f32::max);
            let mut half_len = dims[1].max(0.0) * 0.5 * scale[a];
            if row.kind != shape::CAPSULE {
                // A cylinder's or cone's flat ends: the capsule's caps stop there.
                half_len = (half_len - radius).max(0.0);
            }
            let dir = local[a].normalize_or_zero() * half_len;
            solver::Shape::Capsule {
                a: (centre - dir).to_array(),
                b: (centre + dir).to_array(),
                radius,
            }
        }
    };
    Some((shape, centre))
}

/// Whether `shape` reaches the box `[0, size]` (grown by `margin`).
fn reaches(shape: &solver::Shape, size: Vec3, margin: f32) -> bool {
    let (lo, hi) = match *shape {
        solver::Shape::Sphere { center, radius } => {
            let c = Vec3::from(center);
            (c - radius, c + radius)
        }
        solver::Shape::Box { center, half } => {
            let (c, h) = (Vec3::from(center), Vec3::from(half));
            (c - h, c + h)
        }
        solver::Shape::Capsule { a, b, radius } => {
            let (a, b) = (Vec3::from(a), Vec3::from(b));
            (a.min(b) - radius, a.max(b) + radius)
        }
    };
    hi.cmpge(Vec3::splat(-margin)).all() && lo.cmple(size + margin).all()
}

enum Solver {
    Gas(Box<solver::FluidSystem>),
    Liquid(Box<liquid::LiquidSystem>),
}

impl Solver {
    /// The per-cell density the band shows.
    fn density(&self) -> &wgpu::Buffer {
        match self {
            Solver::Gas(s) => s.extinction_buffer(),
            Solver::Liquid(s) => s.density_buffer(),
        }
    }
    fn begin_submit(&mut self) {
        match self {
            Solver::Gas(s) => s.begin_submit(),
            Solver::Liquid(s) => s.begin_submit(),
        }
    }
    fn encode_step(&mut self, enc: &mut Stream<'_, '_>, dt: f32) {
        match self {
            Solver::Gas(s) => {
                if let Err(e) = s.encode_step(enc, dt) {
                    tracing::warn!(target: "neural_fluids", "fluid step: {e}");
                }
            }
            Solver::Liquid(s) => s.encode_step(enc, dt),
        }
    }
    fn set_scene(&mut self, gravity: [f32; 3], colliders: &[solver::Collider]) {
        match self {
            Solver::Gas(s) => {
                s.set_gravity(gravity);
                s.set_colliders(colliders);
            }
            Solver::Liquid(s) => {
                s.set_gravity(gravity);
                s.set_colliders(colliders);
            }
        }
    }
}

/// The initial fill, computed on a worker.
type Fill = Arc<OnceLock<Vec<[f32; 4]>>>;

struct Volume {
    build: Build,
    solver: Solver,
    /// Bytes the solver holds (its storage buffers).
    bytes: u64,
    fill: Option<Fill>,
    clock: solver::SimClock,
    /// Steps this frame records and where the frame sits between the last
    /// two states.
    due: u32,
    alpha: f32,
    blend: Option<solver::StateBlend>,
    params: wgpu::Buffer,
    /// The band dispatch's group, against the current band texture.
    group: Option<wgpu::BindGroup>,
    /// The band holds this volume's state.
    written: bool,
    /// Each obstacle row's last centre in the grid, for its velocity.
    centres: [Option<Vec3>; MAX_OBSTACLES as usize],
    /// Scene time since the colliders were last mapped.
    since_scene: f32,
    colliders: Vec<solver::Collider>,
}

/// The density texture the march reads the simulated volumes from.
struct Band {
    texture: wgpu::Texture,
    view: wgpu::TextureView,
    side: u32,
    bands: u32,
    /// Per band: the group that empties it (mode 1).
    clears: Vec<wgpu::BindGroup>,
    /// Per band: what it holds is to be emptied before the march reads it.
    stale: Vec<bool>,
}

/// Every simulated and liquid volume of the pass.
#[derive(Default)]
pub struct Simulations {
    fluid: Option<Compiling<FluidKernels>>,
    liquid: Option<Compiling<Arc<liquid::kernels::Pipes>>>,
    volumes: Vec<Option<Volume>>,
    /// What a band's row asked for that did not fit the memory budget (not
    /// retried until it changes).
    refused: Vec<Option<Build>>,
    band: Option<Band>,
    /// A small zeroed buffer the clears bind as their field.
    empty: Option<wgpu::Buffer>,
    /// The scene the colliders were last mapped from.
    scene_seen: Option<(u64, u64)>,
    unsupported_logged: bool,
}

impl Simulations {
    /// The band texture and its layout `(side, bands)`, once a volume
    /// simulates.
    pub fn band(&self) -> Option<(&wgpu::TextureView, u32, u32)> {
        self.band.as_ref().map(|b| (&b.view, b.side, b.bands))
    }

    /// The band texture itself (tests, debug views).
    pub fn texture(&self) -> Option<&wgpu::Texture> {
        self.band.as_ref().map(|b| &b.texture)
    }

    /// Whether the solver for row `index` exists (its kernels built, inside
    /// the budget).
    pub fn is_live(&self, index: usize) -> bool {
        self.volumes.get(index).is_some_and(Option::is_some)
    }

    /// Whether the kernels a frame needs are still compiling.
    pub fn compiling(&self) -> bool {
        self.fluid.as_ref().is_some_and(Compiling::is_pending)
            || self.liquid.as_ref().is_some_and(Compiling::is_pending)
    }

    /// Bytes every live solver holds.
    pub fn bytes(&self) -> u64 {
        self.volumes.iter().flatten().map(|v| v.bytes).sum()
    }

    /// Before the frame: match the solvers to the rows, map the scene into
    /// them and advance their clocks by `dt` seconds of the scene's clock.
    /// `rows` are the volume rows (by index), `obstacles` the placed obstacle
    /// rows, each with the generation of its last readback.
    #[allow(clippy::too_many_arguments)]
    pub fn prepare(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        settings: &NeuralFluidsSettings,
        rows: &[NeuralFluidsVolumeRow],
        rows_generation: u64,
        obstacles: &[NeuralFluidsObstacleRow],
        obstacles_generation: u64,
        dt: f32,
    ) {
        let max = MAX_SIM_VOLUMES as usize;
        if self.volumes.len() != max {
            self.volumes.resize_with(max, || None);
            self.refused.resize(max, None);
        }
        let wanted = |i: usize| rows.get(i).and_then(|r| Kind::of(r).map(|k| (k, r)));
        let highest = (0..max).rev().find(|&i| wanted(i).is_some());
        let Some(highest) = highest else {
            // Nothing simulates: free every solver and the band.
            self.volumes.iter_mut().for_each(|v| *v = None);
            self.refused.iter_mut().for_each(|r| *r = None);
            self.band = None;
            return;
        };
        if device.limits().max_storage_buffers_per_shader_stage < REQUIRED_STORAGE_BUFFERS {
            if !self.unsupported_logged {
                self.unsupported_logged = true;
                tracing::warn!(
                    target: "neural_fluids",
                    "this device binds {} storage buffers per stage; the fluid solver needs {REQUIRED_STORAGE_BUFFERS}: simulated and liquid volumes hold no medium",
                    device.limits().max_storage_buffers_per_shader_stage
                );
            }
            return;
        }
        // Kernels: the solver's (and the band's) for any volume, the liquid's
        // once one is a liquid.
        let fluid = self
            .fluid
            .get_or_insert_with(|| Compiling::start(device, "Neural Fluids Solver", build_fluid_kernels));
        let any_liquid = (0..max).any(|i| wanted(i).is_some_and(|(k, _)| k == Kind::Liquid));
        if any_liquid && self.liquid.is_none() {
            self.liquid = Some(Compiling::start(device, "Neural Fluids Liquid", |device| {
                liquid::kernels::Pipes::build(device)
            }));
        }
        let Some(kernels) = fluid.ready() else {
            return;
        };
        let solver_pipes = kernels.solver.clone();
        let liquid_pipes = self.liquid.as_ref().and_then(|c| c.ready()).cloned();
        self.ensure_band(device, queue, settings.sim_side.clamp(8, 256), highest as u32 + 1);

        for i in 0..max {
            let want = wanted(i).map(|(kind, row)| (Build::new(kind, row, settings), row));
            let keep = match (&self.volumes[i], &want) {
                (Some(v), Some((build, _))) => v.build == *build,
                _ => false,
            };
            if !keep && self.volumes[i].take().is_some() {
                self.mark_stale(i);
            }
            let Some((build, row)) = want else {
                self.refused[i] = None;
                continue;
            };
            if keep || self.refused[i] == Some(build) {
                continue;
            }
            let pipes = match build.kind {
                Kind::Gas => None,
                Kind::Liquid => match &liquid_pipes {
                    Some(p) => Some(p.clone()),
                    None => continue,
                },
            };
            let made = {
                let _owner = helio_core::vram::scope("simulation");
                Volume::new(device, queue, &solver_pipes, pipes.as_ref(), build, row, obstacles, settings)
            };
            let others: u64 = self.volumes.iter().flatten().map(|v| v.bytes).sum();
            if others + made.bytes > settings.sim_memory_bytes {
                tracing::warn!(
                    target: "neural_fluids",
                    "simulated volume {i} needs {} MB; with the others' {} MB it passes the {} MB simulation budget: it holds no medium",
                    made.bytes >> 20,
                    others >> 20,
                    settings.sim_memory_bytes >> 20
                );
                self.refused[i] = Some(build);
                continue;
            }
            self.refused[i] = None;
            self.volumes[i] = Some(made);
            self.mark_stale(i);
        }

        // The scene, when either readback brought something new.
        let scene = (rows_generation, obstacles_generation);
        let remap = self.scene_seen != Some(scene);
        self.scene_seen = Some(scene);
        for (i, slot) in self.volumes.iter_mut().enumerate() {
            let Some(v) = slot else { continue };
            v.since_scene += dt;
            if remap {
                if let Some(row) = rows.get(i) {
                    v.map_scene(row, obstacles);
                }
            }
            let (due, alpha) = v.clock.advance(dt);
            v.due = due;
            v.alpha = alpha;
        }
    }

    fn mark_stale(&mut self, band: usize) {
        if let Some(b) = self.band.as_mut() {
            if let Some(s) = b.stale.get_mut(band) {
                *s = true;
            }
        }
    }

    /// The band texture for `side` texels per side and at least `bands`
    /// bands; remade (every band rewritten) when it does not fit.
    fn ensure_band(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, side: u32, bands: u32) {
        if self.band.as_ref().is_some_and(|b| b.side == side && b.bands >= bands) {
            return;
        }
        let Some(kernels) = self.fluid.as_ref().and_then(Compiling::ready) else {
            return;
        };
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("Neural Fluids Simulation Density"),
            size: wgpu::Extent3d {
                width: side,
                height: side,
                depth_or_array_layers: side * bands,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D3,
            format: BAND_FORMAT,
            // COPY_SRC: reading the density back (tests, debug views).
            usage: wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::STORAGE_BINDING
                | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let view = texture.create_view(&Default::default());
        let empty = self
            .empty
            .get_or_insert_with(|| {
                device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("Neural Fluids Empty Field"),
                    size: 16,
                    usage: wgpu::BufferUsages::STORAGE,
                    mapped_at_creation: false,
                })
            })
            .clone();
        let clears = (0..bands)
            .map(|band| {
                let params = band_params(device, queue, [1, 1, 1], band, side, 1, 0.0);
                band_group(device, &kernels.band_layout, &params, &empty, &view)
            })
            .collect();
        for v in self.volumes.iter_mut().flatten() {
            v.group = None;
            v.written = false;
        }
        self.band = Some(Band {
            texture,
            view,
            side,
            bands,
            clears,
            stale: vec![true; bands as usize],
        });
    }

    /// Record every step due this frame, then each band that changed, into
    /// the frame's stream (before the march reads the band).
    pub fn execute(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, cmds: &mut CommandRecorder<'_>) {
        let Some(kernels) = self.fluid.as_ref().and_then(Compiling::ready) else {
            return;
        };
        let Some(band) = self.band.as_mut() else {
            return;
        };
        let side = band.side;
        for (i, slot) in self.volumes.iter_mut().enumerate() {
            let Some(v) = slot else { continue };
            if i >= band.bands as usize {
                continue;
            }
            v.upload_fill();
            let stepped = v.due > 0;
            if stepped {
                v.solver.begin_submit();
                let dt = v.clock.dt();
                let mut stream = Stream(cmds);
                for k in 0..v.due {
                    if k + 1 == v.due {
                        if let Some(blend) = &v.blend {
                            blend.capture(&mut stream, v.solver.density());
                        }
                    }
                    v.solver.encode_step(&mut stream, dt);
                }
            }
            let source = match v.blend.as_mut() {
                Some(blend) => {
                    let alpha = v.alpha;
                    let mut stream = Stream(cmds);
                    let out = blend.blend(&mut stream, v.solver.density(), alpha).clone();
                    Some(out)
                }
                None => None,
            };
            if !(stepped || v.blend.is_some() || !v.written) {
                continue;
            }
            if v.group.is_none() {
                let field = source.as_ref().unwrap_or(v.solver.density());
                v.group = Some(band_group(device, &kernels.band_layout, &v.params, field, &band.view));
                let (scale, max) = match v.build.kind {
                    Kind::Gas => (1.0, GAS_MAX),
                    Kind::Liquid => (1.0, LIQUID_MAX),
                };
                queue.write_buffer(
                    &v.params,
                    0,
                    bytemuck::bytes_of(&BandParams {
                        dims: [v.build.dims[0], v.build.dims[1], v.build.dims[2], i as u32],
                        side,
                        mode: 0,
                        scale,
                        max_value: max,
                    }),
                );
            }
            dispatch_band(cmds, &kernels.band_pipeline, v.group.as_ref().expect("made above"), side);
            v.written = true;
            band.stale[i] = false;
        }
        // Bands whose volume is gone or not ready: empty, once.
        for i in 0..band.bands as usize {
            if band.stale[i] {
                dispatch_band(cmds, &kernels.band_pipeline, &band.clears[i], side);
                band.stale[i] = false;
            }
        }
    }
}

fn band_params(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    dims: [u32; 3],
    band: u32,
    side: u32,
    mode: u32,
    max_value: f32,
) -> wgpu::Buffer {
    let buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("Neural Fluids Band Params"),
        size: std::mem::size_of::<BandParams>() as u64,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    queue.write_buffer(
        &buffer,
        0,
        bytemuck::bytes_of(&BandParams {
            dims: [dims[0], dims[1], dims[2], band],
            side,
            mode,
            scale: 1.0,
            max_value,
        }),
    );
    buffer
}

fn band_group(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    params: &wgpu::Buffer,
    field: &wgpu::Buffer,
    band: &wgpu::TextureView,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("Neural Fluids Band"),
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: params.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: field.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: wgpu::BindingResource::TextureView(band),
            },
        ],
    })
}

fn dispatch_band(
    cmds: &mut CommandRecorder<'_>,
    pipeline: &wgpu::ComputePipeline,
    group: &wgpu::BindGroup,
    side: u32,
) {
    let mut pass = cmds.begin_compute_pass(&wgpu::ComputePassDescriptor {
        label: Some("Neural Fluids Band"),
        timestamp_writes: None,
    });
    pass.set_pipeline(pipeline);
    pass.set_bind_group(0, group, &[]);
    let groups = side.div_ceil(4);
    pass.dispatch_workgroups(groups, groups, groups);
}

fn liquid_level(level: solver::QualityLevel) -> liquid::LiquidQuality {
    match level {
        solver::QualityLevel::Fastest => liquid::LiquidQuality::Fastest,
        solver::QualityLevel::Fast => liquid::LiquidQuality::Fast,
        solver::QualityLevel::Balanced => liquid::LiquidQuality::Balanced,
        solver::QualityLevel::Faithful => liquid::LiquidQuality::Faithful,
        solver::QualityLevel::Max => liquid::LiquidQuality::Max,
    }
}

/// Run `work` on a worker; its result lands in the returned cell.
fn on_worker(title: &str, work: impl FnOnce() -> Vec<[f32; 4]> + Send + 'static) -> Fill {
    let cell: Fill = Arc::default();
    let out = cell.clone();
    helio_tasks::submit(
        helio_tasks::JobSpec::new(title.to_owned()).owner("helio"),
        move |_| {
            let _ = out.set(work());
        },
    );
    cell
}

impl Volume {
    #[allow(clippy::too_many_arguments)]
    fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        solver_pipes: &Arc<solver::kernels::Pipes>,
        liquid_pipes: Option<&Arc<liquid::kernels::Pipes>>,
        build: Build,
        row: &NeuralFluidsVolumeRow,
        obstacles: &[NeuralFluidsObstacleRow],
        settings: &NeuralFluidsSettings,
    ) -> Volume {
        // Its own context, so its byte count is its own.
        let gpu = Gpu::from_parts(device.clone(), queue.clone());
        let sim = build.sim;
        let size = build.size();
        let fill = sim.domain[0].clamp(0.0, 1.0);
        let open = sim.domain[1] > 0.5;
        let emitter_centre = build.box_to_grid(Vec3::from_slice(&sim.emitter[..3]));
        let emitter_radius = sim.emitter[3].max(0.0);
        let emitter_velocity = Vec3::from_slice(&sim.emitter_velocity[..3]);
        let boundaries = if open {
            solver::Boundaries::open_top()
        } else {
            solver::Boundaries::closed()
        };
        let (solver, fill) = match build.kind {
            Kind::Gas => {
                let preset = solver::FluidPreset::of(build.quality);
                let mut cfg = solver::FluidConfig::new(build.dims, build.dx);
                cfg.projection = build.projection.unwrap_or(preset.projection);
                cfg.quality = preset.quality;
                cfg.substeps = build.substeps;
                let mut species = solver::Species::new("medium", sim.medium[0].max(0.01));
                species.viscosity = sim.medium[1].max(0.0);
                species.dissipation = sim.medium[2].max(0.0);
                // Extinction relative to the volume's `density`.
                species.extinction = 1.0;
                cfg.species = vec![species];
                cfg.vorticity = sim.medium[3].max(0.0);
                cfg.viscosity_iters = if sim.medium[1] > 0.0 { 20 } else { 0 };
                cfg.boundaries = boundaries;
                if emitter_radius > 0.0 {
                    cfg.emitters = vec![solver::Emitter {
                        shape: solver::Shape::Sphere {
                            center: emitter_centre,
                            radius: emitter_radius,
                        },
                        species: Some(0),
                        fraction: 1.0,
                        rate: sim.emitter_velocity[3].max(0.0),
                        velocity: (emitter_velocity.length() > 0.0).then_some(emitter_velocity.to_array()),
                    }];
                }
                let system = solver::FluidSystem::with_pipes(&gpu, solver_pipes, cfg);
                let fill = (fill > 0.0).then(|| {
                    let dims = build.dims;
                    let top = (fill * dims[1] as f32).round() as u32;
                    on_worker("Neural Fluids gas fill", move || {
                        let n = (dims[0] * dims[1] * dims[2]) as usize;
                        (0..n)
                            .map(|c| {
                                let y = (c as u32 / dims[0]) % dims[1];
                                if y < top { [1.0, 0.0, 0.0, 0.0] } else { [0.0; 4] }
                            })
                            .collect()
                    })
                });
                (Solver::Gas(Box::new(system)), fill)
            }
            Kind::Liquid => {
                let pipes = liquid_pipes.expect("the liquid's kernels are built");
                let mut cfg = liquid::LiquidConfig::new(build.dims, build.dx)
                    .with_quality(liquid_level(build.quality));
                cfg.species[0].density = if sim.medium[0] > 0.0 { sim.medium[0] } else { 1000.0 };
                cfg.species[0].viscosity = sim.medium[1].max(0.0);
                if let Some(p) = build.projection {
                    cfg.projection = p;
                }
                if let Some(n) = build.substeps {
                    cfg.substeps = liquid::Substeps::Fixed(n);
                }
                cfg.boundaries = boundaries;
                let ppc = cfg.particles_per_cell;
                // Room for the fill and what the emitter adds, within 8 M.
                cfg.capacity = ((build.cells() as f64 * ppc as f64 * (fill as f64 + 0.25).clamp(0.5, 1.0))
                    as u64)
                    .min(8_000_000) as u32;
                let speed = emitter_velocity.length();
                if emitter_radius > 0.0 && speed > 0.0 {
                    cfg.emitters = vec![liquid::LiquidEmitter::stream(
                        emitter_centre,
                        emitter_velocity.to_array(),
                        emitter_radius,
                        speed,
                        0,
                        build.dx,
                        ppc,
                    )];
                }
                // The colliders at the start, so the fill keeps out of them.
                if let Some(grid) = GridFrame::of(row) {
                    cfg.colliders = obstacles
                        .iter()
                        .filter_map(|o| collider_in(&grid, o))
                        .filter(|(s, _)| reaches(s, size, build.dx))
                        .take(liquid::MAX_COLL)
                        .map(|(shape, _)| solver::Collider::fixed(shape))
                        .collect();
                }
                let seeding = cfg.clone();
                let system = liquid::LiquidSystem::with_pipes(&gpu, solver_pipes, pipes, cfg);
                let fill = (fill > 0.0).then(|| {
                    on_worker("Neural Fluids liquid fill", move || {
                        let hi = [size.x, fill * size.y, size.z];
                        liquid::seed_points(&seeding, seeding.seed, [0.0; 3], hi, 0, |_| true)
                    })
                });
                (Solver::Liquid(Box::new(system)), fill)
            }
        };
        let blend = build
            .interpolate
            .then(|| solver::StateBlend::with_pipes(&gpu, solver_pipes, build.cells() as u32));
        let mut clock = solver::SimClock::new(solver::SimRate {
            hz: settings.sim_rate_hz.max(1.0),
        });
        clock.max_steps = settings.sim_max_steps.clamp(1, liquid::MAX_STEPS_PER_SUBMIT as u32);
        let params = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Neural Fluids Band Params"),
            size: std::mem::size_of::<BandParams>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut volume = Volume {
            build,
            solver,
            bytes: gpu.allocated_bytes(),
            fill,
            clock,
            due: 0,
            alpha: 0.0,
            blend,
            params,
            group: None,
            written: false,
            centres: [None; MAX_OBSTACLES as usize],
            since_scene: 0.0,
            colliders: Vec::with_capacity(liquid::MAX_COLL),
        };
        volume.map_scene(row, obstacles);
        volume
    }

    /// Gravity and the colliders, from the volume's row and the obstacle
    /// rows: each collider's wall velocity is how far its centre moved since
    /// the last mapping.
    fn map_scene(&mut self, row: &NeuralFluidsVolumeRow, obstacles: &[NeuralFluidsObstacleRow]) {
        let Some(grid) = GridFrame::of(row) else {
            return;
        };
        let gravity = grid.vector(GRAVITY).to_array();
        let size = self.build.size();
        let elapsed = std::mem::take(&mut self.since_scene);
        self.colliders.clear();
        for (i, o) in obstacles.iter().enumerate().take(MAX_OBSTACLES as usize) {
            let Some((shape, centre)) = collider_in(&grid, o) else {
                self.centres[i] = None;
                continue;
            };
            let velocity = match self.centres[i] {
                // A jump of more than a few cells is a row that changed
                // owner, not a motion.
                Some(last) if elapsed > 0.0 && (centre - last).length() < 4.0 * self.build.dx.max(0.25) => {
                    (centre - last) / elapsed
                }
                _ => Vec3::ZERO,
            };
            self.centres[i] = Some(centre);
            if self.colliders.len() < liquid::MAX_COLL && reaches(&shape, size, self.build.dx) {
                self.colliders.push(solver::Collider {
                    shape,
                    velocity: velocity.to_array(),
                    kinematic: false,
                });
            }
        }
        self.solver.set_scene(gravity, &self.colliders);
    }

    /// Upload the initial fill once its worker finished (one upload).
    fn upload_fill(&mut self) {
        let Some(points) = self.fill.as_ref().and_then(|f| f.get()) else {
            return;
        };
        match &mut self.solver {
            Solver::Gas(s) => s.upload_species(points),
            Solver::Liquid(s) => {
                s.append_points(points, [0.0; 3]);
            }
        }
        self.fill = None;
        // the band shows the filled state once a step derived it
        self.written = false;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn row_at(centre: Vec3, half: Vec3) -> NeuralFluidsVolumeRow {
        let mut row = NeuralFluidsVolumeRow::default();
        for i in 0..3 {
            let mut axis = [0.0; 4];
            axis[i] = 1.0 / half[i];
            axis[3] = -centre[i] / half[i];
            row.inv[i] = axis;
        }
        row.extent = [half.x, half.y, half.z, 1.0];
        row
    }

    #[test]
    fn a_grid_follows_the_boxs_proportions_with_cubic_cells() {
        let settings = NeuralFluidsSettings {
            sim_side: 64,
            ..NeuralFluidsSettings::default()
        };
        let row = row_at(Vec3::ZERO, Vec3::new(5.0, 3.0, 5.0));
        let b = Build::new(Kind::Gas, &row, &settings);
        assert_eq!(b.dims, [64, 38, 64]);
        assert!((b.dx - 10.0 / 64.0).abs() < 1e-6);
    }

    #[test]
    fn a_sphere_obstacle_lands_in_grid_metres_and_gravity_points_down_the_box() {
        let row = row_at(Vec3::new(10.0, 2.0, 0.0), Vec3::new(2.0, 1.0, 2.0));
        let grid = GridFrame::of(&row).unwrap();
        let g = grid.vector(GRAVITY);
        assert!((g - Vec3::new(0.0, -9.81, 0.0)).length() < 1e-5);
        // A sphere of radius 0.5 at (10.5, 2, 0) in the frame, owner scale 2.
        let mut o = NeuralFluidsObstacleRow {
            inv: [[0.0; 4]; 3],
            kind: helio_neural_fog_api::shape::SPHERE,
            dims: [0.25, 0.0, 0.0],
            softness: 0.0,
            strength: 1.0,
            _pad: [0; 2],
        };
        for i in 0..3 {
            o.inv[i][i] = 0.5;
        }
        o.inv[0][3] = -10.5 * 0.5;
        o.inv[1][3] = -2.0 * 0.5;
        let (shape, centre) = collider_in(&grid, &o).unwrap();
        assert!((centre - Vec3::new(2.5, 1.0, 2.0)).length() < 1e-5, "{centre}");
        match shape {
            solver::Shape::Sphere { radius, .. } => assert!((radius - 0.5).abs() < 1e-5),
            _ => panic!("{shape:?}"),
        }
        // A zeroed (unplaced) row is no collider.
        o.inv = [[0.0; 4]; 3];
        assert!(collider_in(&grid, &o).is_none());
    }

    #[test]
    fn a_capsule_runs_along_its_axis() {
        let row = row_at(Vec3::ZERO, Vec3::splat(2.0));
        let grid = GridFrame::of(&row).unwrap();
        let mut o = NeuralFluidsObstacleRow {
            inv: [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]],
            kind: helio_neural_fog_api::shape::CAPSULE,
            dims: [0.2, 1.0, 2.0],
            softness: 0.0,
            strength: 1.0,
            _pad: [0; 2],
        };
        let (shape, _) = collider_in(&grid, &o).unwrap();
        let solver::Shape::Capsule { a, b, radius } = shape else {
            panic!("{shape:?}")
        };
        assert!((Vec3::from(b) - Vec3::from(a) - Vec3::new(0.0, 0.0, 1.0)).length() < 1e-5);
        assert!((radius - 0.2).abs() < 1e-6);
        o.kind = helio_neural_fog_api::shape::BOX;
        o.dims = [0.5, 0.25, 1.0];
        let (shape, _) = collider_in(&grid, &o).unwrap();
        let solver::Shape::Box { half, .. } = shape else {
            panic!("{shape:?}")
        };
        assert_eq!(half, [0.5, 0.25, 1.0]);
    }
}
