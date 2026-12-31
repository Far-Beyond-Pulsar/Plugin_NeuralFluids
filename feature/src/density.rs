//! The volumes' density for the frame, before anything lights: the shapes in
//! use, the simulated and liquid volumes' steps ([`crate::sim`]), and the
//! shadow they cast.
//!
//! What it publishes ([`DENSITY_KEYS`]) is all a reader of the density needs
//! beside the volume rows (`shaders/neural_fluids_density.wgsl`): the march,
//! later in the frame, and the shadow here. The shadow is a caster in the low
//! part of the frame's sun transmittance
//! (`helio_frame_api::lighting::sun_transmittance`): whatever the sun lights
//! reads it from there, this plugin's own volumes included.

use std::sync::{Arc, Mutex};

use helio_core::gpu_cache::GpuCache;
use helio_core::graph::ports::{
    Access, Buffer, Contract, Extent, Io, Layout, Port, PortDecl, Ports, Texture, TextureType,
    Value,
};
use helio_core::graph::PassIo;
use helio_core::{PassContext, PortReads, PrepareContext, RenderPass, Result as HelioResult};
use helio_frame_api::lighting::sun_transmittance;
use pulsar_scenedb::gpu::BufferHandle;

use crate::pass::{bind, buffer_ty, entry, texture_ty, view};
use crate::shapes::ShapeCache;
use crate::sim::{Simulations, BAND_FORMAT};
use crate::{
    NeuralFluidsSettings, NeuralFluidsVolumeRow, LIQUID_SHAPE_KEY, MAX_SHAPES, MAX_VOLUMES,
    NEURAL_FLUIDS_OBSTACLE_ROWS, NEURAL_FLUIDS_VOLUME_ROWS, SHAPE_SIDE, SIMULATED_SHAPE_KEY,
};

const fn volume_texture(name: &'static str, format: wgpu::TextureFormat) -> Contract<Texture> {
    let mut ty = TextureType::internal(format).extent(Extent::Owned(name));
    ty.dim = wgpu::TextureViewDimension::D3;
    Contract::texture(name, ty)
}

/// The density: `DensityFrame` (a uniform buffer), the shapes' atlas and the
/// simulated volumes' bands. Published while a live volume has a density.
pub const DENSITY_FRAME: Contract<Buffer> = Contract::buffer(
    "neural_fluids_density_frame",
    Layout {
        id: "helio.neural_fluids.density_frame",
        stride: std::mem::size_of::<DensityFrame>() as u64,
    },
);
pub const DENSITY_SHAPES: Contract<Texture> =
    volume_texture("neural_fluids_density_shapes", wgpu::TextureFormat::R8Unorm);
pub const DENSITY_BANDS: Contract<Texture> =
    volume_texture("neural_fluids_density_bands", BAND_FORMAT);

/// What tests and debug views read of the volumes' solvers.
pub struct FluidsProbe {
    /// Whether the first volume's solver runs.
    pub live: bool,
    /// Whether the solvers' kernels are still compiling.
    pub compiling: bool,
    /// [`NeuralFluidsDensityPass::sim_density`].
    pub density: Option<wgpu::Texture>,
}

/// The [`FluidsProbe`] the pass publishes each frame.
pub const NEURAL_FLUIDS_PROBE: Contract<Value<FluidsProbe>> =
    Contract::<Value<FluidsProbe>>::value("neural_fluids_probe", "helio.neural_fluids.probe");

/// The pass's ports.
pub struct NeuralFluidsDensityPorts {
    volumes: Port<Buffer>,
    colliders: Port<Buffer>,
    frame: Port<Buffer>,
    shapes: Port<Texture>,
    bands: Port<Texture>,
    probe: Port<Value<FluidsProbe>>,
    /// The low part of the sun transmittance, where it casts.
    #[expect(
        dead_code,
        reason = "declared so the graph orders the pass after its writer"
    )]
    sun: Option<(Port<Texture>, Port<Buffer>)>,
}

impl NeuralFluidsDensityPorts {
    fn declare_for(io: &mut Io, casting: bool) -> Self {
        Self {
            volumes: io.scene(NEURAL_FLUIDS_VOLUME_ROWS),
            colliders: io.scene(NEURAL_FLUIDS_OBSTACLE_ROWS),
            frame: io.publish("density_frame", DENSITY_FRAME),
            shapes: io.publish("density_shapes", DENSITY_SHAPES),
            bands: io.publish("density_bands", DENSITY_BANDS),
            probe: io.publish("probe", NEURAL_FLUIDS_PROBE),
            sun: casting.then(|| {
                (
                    io.modify(
                        "sun_transmittance_map",
                        sun_transmittance::MAP,
                        Access::ColorAttachment,
                    ),
                    io.read("sun_transmittance_frame", sun_transmittance::FRAME),
                )
            }),
        }
    }
}

impl Ports for NeuralFluidsDensityPorts {
    /// The node's pins: the pass as the feature builds it.
    fn declare(io: &mut Io) -> Self {
        Self::declare_for(io, true)
    }
}

fn declared(casting: bool) -> (Vec<PortDecl>, NeuralFluidsDensityPorts) {
    let mut io = Io::default();
    let ports = NeuralFluidsDensityPorts::declare_for(&mut io, casting);
    (io.into_ports(), ports)
}

/// A 1x1x1 texture of zeros: no medium.
fn no_medium(device: &wgpu::Device, format: wgpu::TextureFormat) -> wgpu::TextureView {
    device
        .create_texture(&wgpu::TextureDescriptor {
            label: Some("Neural Fluids No Density"),
            size: wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D3,
            format,
            usage: wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
            texture_binding_view_dimension: None,
        })
        .create_view(&Default::default())
}

/// `DensityFrame` in `neural_fluids_density.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
struct DensityFrame {
    slot_keys: [u32; MAX_SHAPES as usize],
    atlas_side: u32,
    atlas_slots: u32,
    sim_side: u32,
    sim_bands: u32,
}

/// A row buffer's rows, read back without waiting and without a submit of
/// its own: [`RowReadback::update`] (prepare) asks for a copy when the
/// buffer's version changed and no read is in flight, [`RowReadback::record`]
/// (execute) records it into the frame's stream, the next `update` maps it
/// (the frame was submitted by then) and a later one takes the rows once the
/// map completed (the host polls the device). `generation` counts the reads
/// that arrived.
struct RowReadback<T> {
    label: &'static str,
    staging: Option<wgpu::Buffer>,
    done: Arc<Mutex<Option<bool>>>,
    state: ReadState,
    seen: Option<(u64, u64)>,
    rows: Vec<T>,
    generation: u64,
}

/// Where a [`RowReadback`]'s read is.
enum ReadState {
    Idle,
    /// To record: the source and its version.
    Wanted(wgpu::Buffer, (u64, u64)),
    /// Recorded into a frame not yet known to be submitted.
    Copied((u64, u64)),
    /// Mapping; the rows arrive with the map.
    Mapping((u64, u64)),
}

impl<T: bytemuck::Pod> RowReadback<T> {
    const ROW_BYTES: u64 = std::mem::size_of::<T>() as u64;

    fn new(label: &'static str) -> Self {
        Self {
            label,
            staging: None,
            done: Arc::default(),
            state: ReadState::Idle,
            seen: None,
            rows: Vec::new(),
            generation: 0,
        }
    }

    /// Whether a read is under way, which later `update`s finish.
    fn pending(&self) -> bool {
        !matches!(self.state, ReadState::Idle)
    }

    fn update(&mut self, device: &wgpu::Device, rows: Option<&BufferHandle>) {
        match self.state {
            // The frame that recorded the copy was submitted before this one
            // prepares.
            ReadState::Copied(version) => {
                let done = self.done.clone();
                self.staging
                    .as_ref()
                    .expect("copied into it")
                    .slice(..)
                    .map_async(wgpu::MapMode::Read, move |result| {
                        *done.lock().unwrap_or_else(|e| e.into_inner()) = Some(result.is_ok());
                    });
                self.state = ReadState::Mapping(version);
            }
            ReadState::Mapping(version) => {
                let finished = self.done.lock().unwrap_or_else(|e| e.into_inner()).take();
                if let Some(ok) = finished {
                    self.state = ReadState::Idle;
                    if let (true, Some(staging)) = (ok, self.staging.as_ref()) {
                        if let Ok(data) = staging.slice(..).get_mapped_range() {
                            self.rows.clear();
                            // Mapped ranges are aligned for any row type.
                            self.rows.extend_from_slice(bytemuck::cast_slice(&data));
                            self.seen = Some(version);
                            self.generation += 1;
                        }
                        staging.unmap();
                    }
                }
            }
            ReadState::Idle | ReadState::Wanted(..) => {}
        }
        let Some(rows) = rows else {
            if !self.rows.is_empty() {
                self.rows.clear();
                self.generation += 1;
            }
            self.seen = None;
            if matches!(self.state, ReadState::Wanted(..)) {
                self.state = ReadState::Idle;
            }
            return;
        };
        let version = (rows.epoch, rows.content_generation);
        let size = rows.buffer.size() / Self::ROW_BYTES * Self::ROW_BYTES;
        let busy = matches!(self.state, ReadState::Copied(_) | ReadState::Mapping(_));
        if busy || self.seen == Some(version) || size == 0 {
            return;
        }
        if self.staging.as_ref().is_none_or(|s| s.size() != size) {
            self.staging = Some(device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(self.label),
                size,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            }));
        }
        self.state = ReadState::Wanted(rows.buffer.clone(), version);
    }

    /// Record the copy asked for, if any, into the frame's stream.
    fn record(&mut self, cmds: &mut helio_core::CommandRecorder<'_>) {
        if let ReadState::Wanted(source, version) = &self.state {
            let staging = self.staging.as_ref().expect("made with the wish");
            cmds.copy_buffer_to_buffer(source, 0, staging, 0, staging.size());
            self.state = ReadState::Copied(*version);
        }
    }
}

/// The snippets of the shadow's shader.
pub(crate) const SHADOW_SNIPPETS: [helio_core::shader::ShaderSnippet; 4] = [
    crate::VOLUME_ROW_SNIPPET,
    crate::DENSITY_SNIPPET,
    sun_transmittance::SNIPPET,
    sun_transmittance::WRITER_SNIPPET,
];

/// Draws the volumes into the low part of the frame's sun transmittance.
struct Shadow {
    maps: sun_transmittance::Maps,
    layout: wgpu::BindGroupLayout,
    /// A pipeline a cascade.
    cascades: [wgpu::RenderPipeline; 2],
    sampler: wgpu::Sampler,
}

impl Shadow {
    fn new(device: &wgpu::Device, maps: sun_transmittance::Maps) -> Self {
        let stages = wgpu::ShaderStages::VERTEX_FRAGMENT;
        let rows = buffer_ty(wgpu::BufferBindingType::Storage { read_only: true });
        let uniform = buffer_ty(wgpu::BufferBindingType::Uniform);
        let volume = texture_ty(
            wgpu::TextureSampleType::Float { filterable: true },
            wgpu::TextureViewDimension::D3,
        );
        let filtering = wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering);
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Neural Fluids Shadow"),
            entries: &[
                entry(0, stages, rows),
                entry(1, stages, rows),
                entry(2, stages, uniform),
                entry(3, stages, volume),
                entry(4, stages, volume),
                entry(5, stages, filtering),
                entry(6, stages, uniform),
            ],
        });
        let module = helio_core::shader::module_with(
            device,
            "Neural Fluids Shadow",
            helio_core::include_wgsl!("../shaders/neural_fluids_shadow.wgsl"),
            &SHADOW_SNIPPETS,
        );
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Neural Fluids Shadow"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let cascades = [0.0, 1.0].map(|cascade| {
            let constants = [("CASCADE", cascade)];
            let options = wgpu::PipelineCompilationOptions {
                constants: &constants,
                ..Default::default()
            };
            helio_core::shader::create_render_pipeline(
                device,
                wgpu::RenderPipelineDescriptor {
                    label: Some("Neural Fluids Shadow"),
                    layout: Some(&pipeline_layout),
                    vertex: wgpu::VertexState {
                        module: &module,
                        entry_point: Some("vs_cast"),
                        compilation_options: options.clone(),
                        buffers: &[],
                    },
                    fragment: Some(wgpu::FragmentState {
                        module: &module,
                        entry_point: Some("fs_cast"),
                        compilation_options: options,
                        targets: &[Some(wgpu::ColorTargetState {
                            format: sun_transmittance::FORMAT,
                            blend: Some(sun_transmittance::LOW_BLEND),
                            write_mask: wgpu::ColorWrites::ALL,
                        })],
                    }),
                    primitive: wgpu::PrimitiveState {
                        topology: wgpu::PrimitiveTopology::TriangleStrip,
                        ..Default::default()
                    },
                    depth_stencil: None,
                    multisample: Default::default(),
                    multiview_mask: None,
                    cache: None,
                },
            )
        });
        Self {
            maps,
            layout,
            cascades,
            sampler: device.create_sampler(&wgpu::SamplerDescriptor {
                label: Some("Neural Fluids Shadow"),
                mag_filter: wgpu::FilterMode::Linear,
                min_filter: wgpu::FilterMode::Linear,
                ..Default::default()
            }),
        }
    }
}

/// See the module docs.
pub struct NeuralFluidsDensityPass {
    settings: NeuralFluidsSettings,
    /// The volume rows, read back without waiting (their shape keys for the
    /// atlas, the simulated ones' authoring and boxes for the solvers).
    volumes: RowReadback<NeuralFluidsVolumeRow>,
    /// The shape keys of the live rows (from `volumes`).
    keys: Vec<u32>,
    keys_generation: u64,
    liveness: helio_core::SceneBufferLiveness,
    shapes: ShapeCache,
    /// The simulated and liquid volumes' solvers and their density bands.
    sims: Simulations,
    /// Whether any live volume row asks for simulation (the readback's).
    simulating: bool,
    frame: wgpu::Buffer,
    written: Option<DensityFrame>,
    /// Stand in for the shapes, and the bands, while there are none.
    no_shapes: wgpu::TextureView,
    no_bands: wgpu::TextureView,
    decls: Vec<PortDecl>,
    io: NeuralFluidsDensityPorts,
    shadow: Option<Shadow>,
    cache: GpuCache,
    /// No live volume has a density this frame.
    quiet: bool,
}

impl NeuralFluidsDensityPass {
    pub fn new(device: &wgpu::Device, settings: NeuralFluidsSettings) -> Self {
        let (decls, io) = declared(false);
        Self {
            settings,
            volumes: RowReadback::new("Neural Fluids Volume Readback"),
            keys: Vec::new(),
            keys_generation: 0,
            liveness: helio_core::SceneBufferLiveness::default(),
            shapes: ShapeCache::default(),
            sims: Simulations::default(),
            simulating: false,
            frame: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("Neural Fluids Density Frame"),
                size: std::mem::size_of::<DensityFrame>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            written: None,
            no_shapes: no_medium(device, wgpu::TextureFormat::R8Unorm),
            no_bands: no_medium(device, BAND_FORMAT),
            decls,
            io,
            shadow: None,
            cache: GpuCache::new(),
            quiet: true,
        }
    }

    /// Casts the volumes' shadow into the graph's sun transmittance.
    pub fn casting(mut self, device: &wgpu::Device, maps: sun_transmittance::Maps) -> Self {
        self.shadow = Some(Shadow::new(device, maps));
        (self.decls, self.io) = declared(true);
        self
    }

    /// The simulated volumes' density texture (bands stacked along z, a
    /// band per row index), for tests and debug views. `None` until a volume
    /// simulates.
    pub fn sim_density(&self) -> Option<&wgpu::Texture> {
        self.sims.texture()
    }

    /// The simulated and liquid volumes (tests: whether a solver is live).
    pub fn simulations(&self) -> &Simulations {
        &self.sims
    }

    /// The bands, while a volume simulates.
    fn bands(&self) -> Option<(&wgpu::TextureView, u32, u32)> {
        self.sims.band().filter(|_| self.simulating)
    }

    fn cast(&self, ctx: &mut PassContext, rows: &wgpu::Buffer) {
        let Some(shadow) = &self.shadow else { return };
        let count = (rows.size() / RowReadback::<NeuralFluidsVolumeRow>::ROW_BYTES)
            .min(u64::from(MAX_VOLUMES)) as u32;
        let shapes = self
            .shapes
            .atlas()
            .map_or(&self.no_shapes, |(view, _)| view);
        let bands = self.bands().map_or(&self.no_bands, |(view, _, _)| view);
        let group = self.cache.bind_group(
            ctx.device,
            &wgpu::BindGroupDescriptor {
                label: Some("Neural Fluids Shadow"),
                layout: &shadow.layout,
                entries: &[
                    bind(0, ctx.camera.as_entire_binding()),
                    bind(1, rows.as_entire_binding()),
                    bind(2, self.frame.as_entire_binding()),
                    bind(3, view(shapes)),
                    bind(4, view(bands)),
                    bind(5, wgpu::BindingResource::Sampler(&shadow.sampler)),
                    bind(6, shadow.maps.frame.as_entire_binding()),
                ],
            },
        );
        let mut cmds = ctx.graphics_cmds();
        let mut pass = shadow.maps.draw_low(&mut cmds, "Neural Fluids Shadow");
        pass.set_bind_group(0, Some(&group), &[]);
        for (cascade, pipeline) in (0..).zip(&shadow.cascades) {
            sun_transmittance::Maps::low_viewport(&mut pass, cascade);
            pass.set_pipeline(pipeline);
            pass.draw(0..4, 0..count);
        }
    }
}

impl RenderPass for NeuralFluidsDensityPass {
    fn name(&self) -> &'static str {
        "NeuralFluidsDensity"
    }

    /// A volume's density takes frames to arrive: its row is read back, then
    /// its shape is made on a worker (or its solver's kernels compile), and
    /// only a later frame takes either. A host that renders on demand would
    /// otherwise stop first, and a still view would never show the volume.
    fn needs_frame(&self) -> bool {
        self.volumes.pending() || self.shapes.loading() || self.sims.compiling()
    }

    fn ports(&self) -> &[PortDecl] {
        &self.decls
    }

    fn prepare(&mut self, ctx: &PrepareContext) -> HelioResult<()> {
        let handle = ctx.rows(self.io.volumes);
        let rows = handle.as_ref();
        self.liveness.update(ctx.device, ctx.queue, rows);
        let live = rows.is_some_and(|handle| self.liveness.maybe_live(handle));
        self.volumes.update(ctx.device, rows.filter(|_| live));
        if self.keys_generation != self.volumes.generation {
            self.keys_generation = self.volumes.generation;
            self.keys.clear();
            self.keys.extend(
                self.volumes
                    .rows
                    .iter()
                    .filter(|row| row.enabled != 0)
                    .map(|row| row.shape_key),
            );
        }
        self.shapes.update(ctx.device, ctx.queue, &self.keys);
        // A simulated volume needs no atlas shape: its density comes from the
        // simulation's texture. Nothing to draw until a volume is live and
        // either its shape or the simulation is ready.
        self.simulating = live
            && (self.keys.contains(&SIMULATED_SHAPE_KEY) || self.keys.contains(&LIQUID_SHAPE_KEY));
        // The volume rows (readback): what each solver is built from and its
        // gravity. Its colliders never come back to the CPU: each solver
        // gathers them on the GPU in `execute`.
        let rows: &[NeuralFluidsVolumeRow] = if self.simulating {
            &self.volumes.rows
        } else {
            &[]
        };
        self.sims.prepare(
            ctx.device,
            ctx.queue,
            &self.settings,
            rows,
            self.volumes.generation,
            ctx.time_delta,
        );
        self.quiet = !live || (self.shapes.atlas().is_none() && !self.simulating);
        Ok(())
    }

    fn execute(&mut self, ctx: &mut PassContext) -> HelioResult<()> {
        // The row read rides the frame's stream, quiet or not.
        {
            let mut cmds = ctx.graphics_cmds();
            self.volumes.record(&mut cmds);
        }
        let rows = ctx.rows(self.io.volumes);
        let Some(rows) = rows.filter(|_| !self.quiet) else {
            self.quiet = true;
            return Ok(());
        };
        if self.simulating {
            // The placed colliders the solvers gather (absent without a producer).
            let colliders = ctx.rows(self.io.colliders);
            let mut cmds = ctx.graphics_cmds();
            self.sims
                .execute(ctx.device, ctx.queue, &mut cmds, &rows, colliders.as_ref());
        }
        let keys = self.shapes.atlas().map_or(&[][..], |(_, keys)| keys);
        let mut slot_keys = [0u32; MAX_SHAPES as usize];
        slot_keys[..keys.len()].copy_from_slice(keys);
        let (sim_side, sim_bands) = self
            .bands()
            .map_or((0, 0), |(_, side, bands)| (side, bands));
        let frame = DensityFrame {
            slot_keys,
            atlas_side: SHAPE_SIDE,
            atlas_slots: keys.len() as u32,
            sim_side,
            sim_bands,
        };
        if self.written != Some(frame) {
            helio_core::upload::write_buffer(ctx.queue, &self.frame, 0, bytemuck::bytes_of(&frame));
            self.written = Some(frame);
        }
        self.cache.end_frame();
        self.cast(ctx, &rows.buffer);
        Ok(())
    }

    fn publish(&self, ports: &mut PassIo<'_>) {
        ports.publish(
            self.io.probe,
            FluidsProbe {
                live: self.sims.is_live(0),
                compiling: self.sims.compiling(),
                density: self.sims.texture().cloned(),
            },
        );
        if self.quiet {
            return;
        }
        let shapes = self
            .shapes
            .atlas()
            .map_or(&self.no_shapes, |(view, _)| view);
        let bands = self.bands().map_or(&self.no_bands, |(view, _, _)| view);
        ports.publish_buffer(self.io.frame, &self.frame);
        ports.publish_view(self.io.shapes, shapes);
        ports.publish_view(self.io.bands, bands);
    }
}
