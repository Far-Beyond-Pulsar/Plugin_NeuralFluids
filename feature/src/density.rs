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
use helio_core::{PassContext, PrepareContext, RenderPass, Result as HelioResult};
use helio_frame_api::lighting::sun_transmittance;
use pulsar_scenedb::gpu::{BufferHandle, BufferKey};

use crate::pass::{bind, buffer_ty, entry, texture_ty, view};
use crate::shapes::ShapeCache;
use crate::sim::Simulations;
use crate::{
    NeuralFluidsSettings, NeuralFluidsVolumeRow, LIQUID_SHAPE_KEY, MAX_SHAPES, MAX_VOLUMES,
    NEURAL_FLUIDS_OBSTACLES, NEURAL_FLUIDS_VOLUMES, SHAPE_SIDE, SIMULATED_SHAPE_KEY,
};

/// Graph keys of the density: `DensityFrame` (a uniform buffer), the shapes'
/// atlas and the simulated volumes' bands (3D textures). Published while a
/// live volume has a density.
pub const DENSITY_FRAME: &str = "neural_fluids_density_frame";
pub const DENSITY_SHAPES: &str = "neural_fluids_density_shapes";
pub const DENSITY_BANDS: &str = "neural_fluids_density_bands";
pub const DENSITY_KEYS: [&str; 3] = [DENSITY_FRAME, DENSITY_SHAPES, DENSITY_BANDS];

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
    /// Stands in for the shapes, or the bands, while there are none.
    nothing: wgpu::TextureView,
    shadow: Option<Shadow>,
    cache: GpuCache,
    /// No live volume has a density this frame.
    quiet: bool,
}

impl NeuralFluidsDensityPass {
    pub fn new(device: &wgpu::Device, settings: NeuralFluidsSettings) -> Self {
        // One cell of no medium.
        let nothing = device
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
                format: wgpu::TextureFormat::Rgba16Float,
                usage: wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
                texture_binding_view_dimension: None,
            })
            .create_view(&Default::default());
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
            nothing,
            shadow: None,
            cache: GpuCache::new(),
            quiet: true,
        }
    }

    /// Casts the volumes' shadow into the graph's sun transmittance.
    pub fn casting(mut self, device: &wgpu::Device, maps: sun_transmittance::Maps) -> Self {
        self.shadow = Some(Shadow::new(device, maps));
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
        let shapes = self.shapes.atlas().map_or(&self.nothing, |(view, _)| view);
        let bands = self.bands().map_or(&self.nothing, |(view, _, _)| view);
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

    fn scene_buffers(&self) -> &'static [&'static str] {
        &[NEURAL_FLUIDS_VOLUMES, NEURAL_FLUIDS_OBSTACLES]
    }

    fn writes(&self) -> &'static [&'static str] {
        &DENSITY_KEYS
    }

    fn prepare(&mut self, ctx: &PrepareContext) -> HelioResult<()> {
        let rows = ctx.scene_buffers.get(BufferKey::of(NEURAL_FLUIDS_VOLUMES));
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

    fn render_pass_descriptor<'a>(
        &'a self,
        _target: &'a wgpu::TextureView,
        _depth: &'a wgpu::TextureView,
        _resources: &'a helio_core::ResourceRegistry<'a>,
    ) -> Option<wgpu::RenderPassDescriptor<'a>> {
        // The pass records its own passes on the graphics stream.
        None
    }

    fn execute(&mut self, ctx: &mut PassContext) -> HelioResult<()> {
        // The row read rides the frame's stream, quiet or not.
        {
            let mut cmds = ctx.graphics_cmds();
            self.volumes.record(&mut cmds);
        }
        let rows = ctx
            .scene_buffers
            .get(BufferKey::of(NEURAL_FLUIDS_VOLUMES))
            .cloned();
        let Some(rows) = rows.filter(|_| !self.quiet) else {
            self.quiet = true;
            return Ok(());
        };
        if self.simulating {
            // The placed colliders the solvers gather (absent without a producer).
            let colliders = ctx
                .scene_buffers
                .get(BufferKey::of(NEURAL_FLUIDS_OBSTACLES))
                .cloned();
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

    fn publish<'a>(&self, frame: &mut helio_core::ResourceRegistry<'a>) {
        if self.quiet {
            return;
        }
        let shapes = self.shapes.atlas().map_or(&self.nothing, |(view, _)| view);
        let bands = self.bands().map_or(&self.nothing, |(view, _, _)| view);
        frame.write_buffer_binding(DENSITY_FRAME, &self.frame, "NeuralFluidsDensity");
        frame.write_texture_binding(DENSITY_SHAPES, shapes, "NeuralFluidsDensity");
        frame.write_texture_binding(DENSITY_BANDS, bands, "NeuralFluidsDensity");
    }
}
