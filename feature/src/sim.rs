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
//! - Gravity: from the volume's row the pass reads back without waiting,
//!   mapped into the grid's axes.
//! - Colliders: on the GPU only. The frame's collision sources flagged for
//!   fluids, placed by the plugin's table (`helio_frame_api::collision`,
//!   `PlacedCollider`), are gathered per volume by one dispatch
//!   (`shaders/neural_fluids_colliders.wgsl`): each row mapped into the
//!   volume's grid (its own axes, metres from its low corner; read from the
//!   volume's row on the GPU), culled against the grid, written in row order
//!   into the solver's collider table (`nf_solver::ColliderTable`, at most
//!   [`SIM_COLLIDERS`]) with its linear and angular velocity. It runs on a frame
//!   that steps, and only when the placed rows or the volume rows changed
//!   (their buffer versions) or the solver is new: a collider that moves
//!   changes its row, one that stands still costs nothing. Nothing is read
//!   back.

use std::sync::{Arc, OnceLock};

use glam::{Mat3, Vec3};
use helio_core::compile::Compiling;
use helio_core::BufferHandle;
use helio_core::{CommandRecorder, ComputeCmds};
use nf_core::{ComputeRecorder, Encoder, Gpu};
use nf_liquid as liquid;
use nf_solver as solver;

use crate::{
    NeuralFluidsSettings, NeuralFluidsSimRow, NeuralFluidsVolumeRow, LIQUID_SHAPE_KEY,
    MAX_SIM_VOLUMES, SIMULATED_SHAPE_KEY,
};

/// Colliders one simulated volume's solver holds: the gather keeps the
/// placed colliders that reach the volume's grid, in row order, up to this
/// many (later ones are not walls to it). A table of 256 is 32 KB of records
/// plus 32 bytes of tile mask per 8^3 cells (128 KB at 128^3), and a cell
/// query visits only the colliders near its tile, so the step's cost does not
/// grow with it (README, "Collision sources").
pub const SIM_COLLIDERS: u32 = 256;

/// The solver's collider record (`nf_solver::ColliderRecord`), included by the
/// gather.
pub const SOLVER_COLLIDER_SNIPPET: helio_core::shader::ShaderSnippet =
    helio_core::shader::ShaderSnippet::new(
        "//!use nf_solver_colliders",
        solver::kernels::COLLIDER_WGSL,
    );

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
pub(crate) const GAS_MAX: f32 = 16.0;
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

/// `GatherParams` in `shaders/neural_fluids_colliders.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct GatherParams {
    band: u32,
    capacity: u32,
    tiles: u32,
    _pad: u32,
    size: [f32; 4],
}

/// The solver's kernels, the band's pipeline and the collider gather, built
/// off the frame.
struct FluidKernels {
    solver: Arc<solver::kernels::Pipes>,
    band_pipeline: wgpu::ComputePipeline,
    band_layout: wgpu::BindGroupLayout,
    gather_pipeline: wgpu::ComputePipeline,
    gather_layout: wgpu::BindGroupLayout,
}

/// The snippets the collider gather reads: the frame's collision contract,
/// the volume row and the solver's record.
pub fn gather_snippets() -> [helio_core::shader::ShaderSnippet; 3] {
    [
        helio_frame_api::collision::SNIPPET,
        crate::VOLUME_ROW_SNIPPET,
        SOLVER_COLLIDER_SNIPPET,
    ]
}

fn build_gather(device: &wgpu::Device) -> (wgpu::ComputePipeline, wgpu::BindGroupLayout) {
    let module = helio_core::shader::module_with(
        device,
        "Neural Fluids Colliders",
        helio_core::include_wgsl!("../shaders/neural_fluids_colliders.wgsl"),
        &gather_snippets(),
    );
    let storage = |binding, read_only| wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    };
    let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("Neural Fluids Colliders BGL"),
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
            storage(1, true),
            storage(2, true),
            storage(3, false),
            storage(4, false),
        ],
    });
    let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("Neural Fluids Colliders PL"),
        bind_group_layouts: &[Some(&layout)],
        immediate_size: 0,
    });
    let pipeline = helio_core::shader::create_compute_pipeline(
        device,
        wgpu::ComputePipelineDescriptor {
            label: Some("Neural Fluids Colliders"),
            layout: Some(&pipeline_layout),
            module: &module,
            entry_point: Some("cs_gather"),
            compilation_options: Default::default(),
            cache: None,
        },
    );
    (pipeline, layout)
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
    let (gather_pipeline, gather_layout) = build_gather(device);
    FluidKernels {
        solver,
        band_pipeline,
        band_layout,
        gather_pipeline,
        gather_layout,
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
        let dims = (2.0 * half / dx)
            .round()
            .as_uvec3()
            .max(glam::UVec3::splat(8));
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
        Vec3::new(
            self.dims[0] as f32,
            self.dims[1] as f32,
            self.dims[2] as f32,
        ) * self.dx
    }

    /// A point of the box's `[-1, 1]^3` in grid metres.
    fn box_to_grid(&self, b: Vec3) -> [f32; 3] {
        ((b.clamp(Vec3::splat(-1.0), Vec3::ONE) * 0.5 + 0.5) * self.size()).to_array()
    }

    fn cells(&self) -> usize {
        (self.dims[0] * self.dims[1] * self.dims[2]) as usize
    }
}

/// A volume's box axes in the frame (rows: its unit axes): frame directions
/// into its grid's axes. The row's matrix is axis i over half extent i.
fn grid_axes(row: &NeuralFluidsVolumeRow) -> Option<Mat3> {
    let half = Vec3::from_slice(&row.extent[..3]);
    let m = Mat3::from_cols(
        Vec3::new(row.inv[0][0], row.inv[1][0], row.inv[2][0]),
        Vec3::new(row.inv[0][1], row.inv[1][1], row.inv[2][1]),
        Vec3::new(row.inv[0][2], row.inv[1][2], row.inv[2][2]),
    );
    if m.determinant().abs() < 1e-12 {
        return None;
    }
    Some(Mat3::from_cols(m.row(0) * half.x, m.row(1) * half.y, m.row(2) * half.z).transpose())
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
    fn set_gravity(&mut self, gravity: [f32; 3]) {
        match self {
            Solver::Gas(s) => s.set_gravity(gravity),
            Solver::Liquid(s) => s.set_gravity(gravity),
        }
    }
    fn colliders(&mut self) -> &mut solver::ColliderTable {
        match self {
            Solver::Gas(s) => s.colliders(),
            Solver::Liquid(s) => s.colliders(),
        }
    }
    fn fields(&self) -> (&solver::MacBuffers, &solver::ColliderTable) {
        match self {
            Solver::Gas(s) => (&s.g, s.collider_table()),
            Solver::Liquid(s) => (&s.g, s.collider_table()),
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
    /// The collider gather's parameters (written once) and its group with
    /// the buffers it was made for.
    gather_params: wgpu::Buffer,
    gather_group: Option<(wgpu::BindGroup, wgpu::Buffer, wgpu::Buffer)>,
    /// The (volume rows, placed colliders) versions the last gather read.
    gathered: Option<(u64, u64, Option<(u64, u64)>)>,
    /// Gathers recorded so far.
    gathers: u64,
}

/// A simulated volume's fields (tests, debug views).
pub struct VolumeFields<'a> {
    pub dims: [u32; 3],
    pub dx: f32,
    /// Face velocities along x, y, z (MAC grid).
    pub velocity: [&'a wgpu::Buffer; 3],
    /// Per cell: 0 air, 1 medium, 2 solid.
    pub labels: &'a wgpu::Buffer,
    /// Per cell: the collider record holding it (0 none).
    pub solid: &'a wgpu::Buffer,
    /// The solver's collider table (`nf_solver::ColliderRecord`s, the header first).
    pub colliders: &'a wgpu::Buffer,
    /// Collider gathers recorded since the solver was made.
    pub gathers: u64,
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
    /// One zero placed collider, gathered when no table is published.
    no_colliders: Option<wgpu::Buffer>,
    /// The volume rows' generation gravity was last mapped from.
    rows_seen: Option<u64>,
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

    /// Row `index`'s solver fields, while it is live (tests, debug views).
    pub fn fields(&self, index: usize) -> Option<VolumeFields<'_>> {
        let v = self.volumes.get(index)?.as_ref()?;
        let (g, colliders) = v.solver.fields();
        Some(VolumeFields {
            dims: v.build.dims,
            dx: v.build.dx,
            velocity: [&g.u, &g.v, &g.w],
            labels: &g.label,
            solid: &g.solid,
            colliders: colliders.buffer(),
            gathers: v.gathers,
        })
    }

    /// Before the frame: match the solvers to the rows, map gravity into them
    /// and advance their clocks by `dt` seconds of the scene's clock. `rows`
    /// are the volume rows (by index) with the generation of their readback.
    pub fn prepare(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        settings: &NeuralFluidsSettings,
        rows: &[NeuralFluidsVolumeRow],
        rows_generation: u64,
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
        let fluid = self.fluid.get_or_insert_with(|| {
            Compiling::start(device, "Neural Fluids Solver", build_fluid_kernels)
        });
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
        self.ensure_band(
            device,
            queue,
            settings.sim_side.clamp(8, 256),
            highest as u32 + 1,
        );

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
                Volume::new(
                    device,
                    queue,
                    &solver_pipes,
                    pipes.as_ref(),
                    build,
                    row,
                    i as u32,
                    settings,
                )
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

        // Gravity, when the readback brought new rows.
        let remap = self.rows_seen != Some(rows_generation);
        self.rows_seen = Some(rows_generation);
        for (i, slot) in self.volumes.iter_mut().enumerate() {
            let Some(v) = slot else { continue };
            if remap {
                if let Some(row) = rows.get(i) {
                    v.map_gravity(row);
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
        if self
            .band
            .as_ref()
            .is_some_and(|b| b.side == side && b.bands >= bands)
        {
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
            texture_binding_view_dimension: None,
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

    /// Record each volume's collider gather (when its inputs changed), every
    /// step due this frame, then each band that changed, into the frame's
    /// stream (before the march reads the band). `rows` is the volume rows'
    /// buffer, `colliders` the placed colliders' (absent without a producer).
    pub fn execute(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        cmds: &mut CommandRecorder<'_>,
        rows: &BufferHandle,
        colliders: Option<&BufferHandle>,
    ) {
        let Some(kernels) = self.fluid.as_ref().and_then(Compiling::ready) else {
            return;
        };
        let Some(band) = self.band.as_mut() else {
            return;
        };
        let no_colliders = self.no_colliders.get_or_insert_with(|| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("Neural Fluids No Colliders"),
                size: std::mem::size_of::<helio_frame_api::collision::PlacedCollider>() as u64,
                usage: wgpu::BufferUsages::STORAGE,
                mapped_at_creation: false,
            })
        });
        let placed = colliders.map_or(&*no_colliders, |h| &h.buffer);
        let versions = (
            rows.epoch,
            rows.content_generation,
            colliders.map(|h| (h.epoch, h.content_generation)),
        );
        let side = band.side;
        for (i, slot) in self.volumes.iter_mut().enumerate() {
            let Some(v) = slot else { continue };
            if i >= band.bands as usize {
                continue;
            }
            v.upload_fill();
            let stepped = v.due > 0;
            if stepped {
                // Only the steps read the colliders.
                if v.gathered != Some(versions) {
                    v.gather(device, cmds, kernels, &rows.buffer, placed);
                    v.gathered = Some(versions);
                }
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
                v.group = Some(band_group(
                    device,
                    &kernels.band_layout,
                    &v.params,
                    field,
                    &band.view,
                ));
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
            dispatch_band(
                cmds,
                &kernels.band_pipeline,
                v.group.as_ref().expect("made above"),
                side,
            );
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

/// Whether the job that computes `fill` ended without it.
fn is_lost(fill: &Fill) -> bool {
    // The count first: a job that ends in between has set the cell by then, which the
    // fence makes seen here.
    let has_ended = Arc::strong_count(fill) == 1;
    std::sync::atomic::fence(std::sync::atomic::Ordering::Acquire);
    has_ended && fill.get().is_none()
}

impl Volume {
    #[expect(clippy::too_many_arguments)]
    fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        solver_pipes: &Arc<solver::kernels::Pipes>,
        liquid_pipes: Option<&Arc<liquid::kernels::Pipes>>,
        build: Build,
        row: &NeuralFluidsVolumeRow,
        index: u32,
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
                cfg.max_colliders = SIM_COLLIDERS;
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
                        velocity: (emitter_velocity.length() > 0.0)
                            .then_some(emitter_velocity.to_array()),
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
                                if y < top {
                                    [1.0, 0.0, 0.0, 0.0]
                                } else {
                                    [0.0; 4]
                                }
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
                cfg.max_colliders = SIM_COLLIDERS;
                cfg.species[0].density = if sim.medium[0] > 0.0 {
                    sim.medium[0]
                } else {
                    1000.0
                };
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
                cfg.capacity = ((build.cells() as f64
                    * ppc as f64
                    * (fill as f64 + 0.25).clamp(0.5, 1.0)) as u64)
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
                // The fill ignores the colliders: the solver drops the
                // particles that start inside one on the GPU, against the
                // gathered table, before its first step.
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
        clock.max_steps = settings
            .sim_max_steps
            .clamp(1, liquid::MAX_STEPS_PER_SUBMIT as u32);
        let params = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Neural Fluids Band Params"),
            size: std::mem::size_of::<BandParams>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut solver = solver;
        let table = solver.colliders();
        let gather = GatherParams {
            band: index,
            capacity: table.capacity(),
            tiles: table.tiles(),
            _pad: 0,
            size: [size.x, size.y, size.z, build.dx],
        };
        // The host writes the table from now on (the gather).
        table.written_on_gpu();
        let gather_params = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Neural Fluids Colliders Params"),
            size: std::mem::size_of::<GatherParams>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        queue.write_buffer(&gather_params, 0, bytemuck::bytes_of(&gather));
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
            gather_params,
            gather_group: None,
            gathered: None,
            gathers: 0,
        };
        volume.map_gravity(row);
        volume
    }

    /// Gravity in the grid's axes, from the volume's row.
    fn map_gravity(&mut self, row: &NeuralFluidsVolumeRow) {
        if let Some(axes) = grid_axes(row) {
            self.solver.set_gravity((axes * GRAVITY).to_array());
        }
    }

    /// Record the collider gather into the solver's table: the placed
    /// colliders mapped into this volume's grid, read from `rows` (the
    /// volume rows) and `placed` on the GPU.
    fn gather(
        &mut self,
        device: &wgpu::Device,
        cmds: &mut CommandRecorder<'_>,
        kernels: &FluidKernels,
        rows: &wgpu::Buffer,
        placed: &wgpu::Buffer,
    ) {
        let made = self
            .gather_group
            .as_ref()
            .is_some_and(|(_, r, p)| r == rows && p == placed);
        if !made {
            let table = self.solver.colliders();
            let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("Neural Fluids Colliders"),
                layout: &kernels.gather_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: self.gather_params.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: rows.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: placed.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: table.buffer().as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: table.mask_args().as_entire_binding(),
                    },
                ],
            });
            self.gather_group = Some((group, rows.clone(), placed.clone()));
        }
        {
            let mut pass = cmds.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("Neural Fluids Colliders"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&kernels.gather_pipeline);
            pass.set_bind_group(0, &self.gather_group.as_ref().expect("made above").0, &[]);
            pass.dispatch_workgroups(1, 1, 1);
        }
        self.solver.colliders().written_on_gpu();
        self.gathers += 1;
    }

    /// Upload the initial fill once its worker finished (one upload).
    fn upload_fill(&mut self) {
        let Some(fill) = &self.fill else {
            return;
        };
        if is_lost(fill) {
            tracing::warn!("neural fluids: the initial fill was not made; the volume starts empty");
            self.fill = None;
            return;
        }
        let Some(points) = fill.get() else {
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
    fn a_dead_fill_job_is_seen_to_be_lost() {
        let fill = on_worker("A fill that fails", || panic!("expected by the test"));
        let started = std::time::Instant::now();
        while !is_lost(&fill) {
            assert!(started.elapsed().as_secs() < 30, "still waiting");
            std::thread::yield_now();
        }
        let made = on_worker("A fill", Vec::new);
        while made.get().is_none() {
            std::thread::yield_now();
        }
        assert!(!is_lost(&made));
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
    fn gravity_points_down_the_box_in_its_own_axes() {
        let row = row_at(Vec3::new(10.0, 2.0, 0.0), Vec3::new(2.0, 1.0, 2.0));
        let g = grid_axes(&row).unwrap() * GRAVITY;
        assert!((g - Vec3::new(0.0, -9.81, 0.0)).length() < 1e-5);
        // A box turned a quarter turn about z: its own y is the frame's -x, so
        // gravity pulls along its own -x.
        let mut turned = row_at(Vec3::ZERO, Vec3::ONE);
        for (i, a) in [Vec3::Y, -Vec3::X, Vec3::Z].iter().enumerate() {
            turned.inv[i] = [a.x, a.y, a.z, 0.0];
        }
        let g = grid_axes(&turned).unwrap() * GRAVITY;
        assert!((g - Vec3::new(-9.81, 0.0, 0.0)).length() < 1e-5, "{g}");
    }
}
