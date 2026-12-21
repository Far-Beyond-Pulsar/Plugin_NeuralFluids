//! The neural fluids pass: resolve, march, temporal and composite in one node.
//!
//! Per frame, on the graphics stream:
//! 1. `cs_resolve`: the sun and each volume's local lights.
//! 2. `cs_march` (the reduced grid): scatter and transmittance.
//! 3. `cs_temporal`: blended with last frame's, reprojected at the in-scatter
//!    weighted mean distance.
//! 4. A full-screen pass: bilateral upsample and `color * T + S`.
//!
//! While no volume row is live the pass draws nothing and publishes its input
//! as its output, so the feature with no component is the identity.

use std::sync::{Arc, Mutex};

use helio_core::gpu_cache::GpuCache;
use helio_core::graph::{ResourceBuilder, ResourceSize};
use helio_core::{
    DebugViewDescriptor, PassContext, PrepareContext, RenderPass, ResourceKey,
    Result as HelioResult,
};
use helio_frame_api::{gbuffer, history};
use pulsar_scenedb::gpu::{BufferHandle, BufferKey};

use crate::shapes::ShapeCache;
use crate::weights::MlpWeights;
use crate::{
    NeuralFluidsSettings, NeuralFluidsVolumeRow, LIQUID_SHAPE_KEY, MAX_SHAPES, MAX_SIM_VOLUMES,
    NEURAL_FLUIDS_HDR, NEURAL_FLUIDS_OBSTACLES, NEURAL_FLUIDS_VOLUMES, SIMULATED_SHAPE_KEY,
    SHAPE_SIDE,
};
use crate::liquid;

/// The first of the neural fluids debug views' modes.
pub const DEBUG_VIEW_FIRST: u32 = 420;

pub const DEBUG_VIEWS: [DebugViewDescriptor; 2] = [
    DebugViewDescriptor {
        name: "Neural Fluids: Scatter",
        debug_mode: DEBUG_VIEW_FIRST,
        description: "The light the fog scatters and emits, on black",
    },
    DebugViewDescriptor {
        name: "Neural Fluids: Transmittance",
        debug_mode: DEBUG_VIEW_FIRST + 1,
        description: "How much of the picture the fog lets through (white: all)",
    },
];

fn debug_view_of(mode: u32) -> u32 {
    match mode.checked_sub(DEBUG_VIEW_FIRST) {
        Some(n) if (n as usize) < DEBUG_VIEWS.len() => n + 1,
        _ => 0,
    }
}

const WEIGHTS_FILE: &[u8] = include_bytes!("../assets/weights.bin");
const FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
/// The simulation's fixed step in seconds.
const SIM_DT: f32 = 1.0 / 60.0;
/// `Resolved` in the march shader: four words, 64 counts, 256 light indices.
const RESOLVED_BYTES: u64 = (4 + 64 + 256) * 4;
const ROW_BYTES: u64 = std::mem::size_of::<NeuralFluidsVolumeRow>() as u64;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Globals {
    slot_keys: [u32; MAX_SHAPES as usize],
    low_size: [u32; 2],
    full_size: [u32; 2],
    frame: u32,
    steps: u32,
    ms_interval: u32,
    local_lights: u32,
    atlas_side: u32,
    atlas_slots: u32,
    // The simulation's voxels per side and bands stacked along z (0: none).
    sim_side: u32,
    sim_bands: u32,
    // Four words: the shader's struct pads to its 16-byte alignment (96 bytes
    // in all), and this mirrors that size.
    _pad: [u32; 4],
}

/// `SimParams` in the simulation shader (`shaders/neural_fluids_sim.wgsl`).
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct SimParams {
    side: u32,
    bands: u32,
    dt: f32,
    time: f32,
    /// xyz the wind's world direction (unit), w its speed in metres per second.
    wind: [f32; 4],
    turbulence: f32,
    dissipation: f32,
    inflow: f32,
    frame: u32,
    // Four words: the shader's struct pads to its 16-byte alignment (64 bytes
    // in all), and this mirrors that size.
    _pad: [u32; 4],
}

/// The simulated volumes' density: a ping-pong pair of 3D textures whose bands
/// (a band is one volume's row index) stack along z like the shape atlas. Each
/// view keeps its texture alive; `sim_write_idx` says which was written last.
struct SimTextures {
    side: u32,
    bands: u32,
    textures: [wgpu::Texture; 2],
    views: [wgpu::TextureView; 2],
}

impl SimTextures {
    /// The pair as `(read, write)` for this frame's step.
    fn pair(&self, write_idx: usize) -> (&wgpu::TextureView, &wgpu::TextureView) {
        let read = 1 - write_idx;
        (&self.views[read], &self.views[write_idx])
    }

    /// The texture written most recently.
    fn latest(&self, write_idx: usize) -> &wgpu::Texture {
        &self.textures[write_idx]
    }
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct TemporalParams {
    blend: f32,
    valid: u32,
    low_size: [u32; 2],
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct CompositeParams {
    low_size: [u32; 2],
    debug_view: u32,
    _pad: u32,
}

struct Targets {
    low: [u32; 2],
    full: [u32; 2],
    scatter: wgpu::TextureView,
    info: wgpu::TextureView,
    history: [wgpu::TextureView; 2],
}

/// The shape keys the live volume rows hold, read back without waiting.
struct KeyReadback {
    staging: Option<wgpu::Buffer>,
    done: Arc<Mutex<Option<bool>>>,
    in_flight: Option<(u64, u64)>,
    seen: Option<(u64, u64)>,
    keys: Vec<u32>,
}

impl KeyReadback {
    fn new() -> Self {
        Self {
            staging: None,
            done: Arc::default(),
            in_flight: None,
            seen: None,
            keys: Vec::new(),
        }
    }

    fn update(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, rows: Option<&BufferHandle>) {
        if let Some(version) = self.in_flight {
            let finished = self.done.lock().unwrap_or_else(|e| e.into_inner()).take();
            if let Some(ok) = finished {
                self.in_flight = None;
                if let (true, Some(staging)) = (ok, self.staging.as_ref()) {
                    if let Ok(data) = staging.slice(..).get_mapped_range() {
                        self.keys = data
                            .chunks_exact(ROW_BYTES as usize)
                            .map(|row| bytemuck::pod_read_unaligned::<NeuralFluidsVolumeRow>(row))
                            .filter(|row| row.enabled != 0)
                            .map(|row| row.shape_key)
                            .collect();
                        self.seen = Some(version);
                    }
                    staging.unmap();
                }
            }
        }
        let Some(rows) = rows else {
            self.keys.clear();
            self.seen = None;
            return;
        };
        let version = (u64::from(rows.epoch), u64::from(rows.content_generation));
        let size = rows.buffer.size() / ROW_BYTES * ROW_BYTES;
        if self.in_flight.is_some() || self.seen == Some(version) || size == 0 {
            return;
        }
        if self.staging.as_ref().is_none_or(|s| s.size() != size) {
            self.staging = Some(device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("Neural Fluids Key Readback"),
                size,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            }));
        }
        let staging = self.staging.as_ref().expect("made above");
        let mut encoder = device.create_command_encoder(&Default::default());
        encoder.copy_buffer_to_buffer(&rows.buffer, 0, staging, 0, size);
        queue.submit([encoder.finish()]);
        let done = self.done.clone();
        staging
            .slice(..)
            .map_async(wgpu::MapMode::Read, move |result| {
                *done.lock().unwrap_or_else(|e| e.into_inner()) = Some(result.is_ok());
            });
        self.in_flight = Some(version);
    }
}

pub struct NeuralFluidsPass {
    settings: NeuralFluidsSettings,
    input: &'static str,
    alias: Option<&'static str>,
    format: wgpu::TextureFormat,
    has_reprojection: bool,

    resolve_pipeline: wgpu::ComputePipeline,
    march_pipeline: wgpu::ComputePipeline,
    march_layout: wgpu::BindGroupLayout,
    sim_pipeline: wgpu::ComputePipeline,
    sim_layout: wgpu::BindGroupLayout,
    temporal_pipeline: wgpu::ComputePipeline,
    temporal_layout: wgpu::BindGroupLayout,
    composite_pipeline: wgpu::RenderPipeline,
    composite_layout: wgpu::BindGroupLayout,
    shadow_sampler: wgpu::Sampler,
    linear_sampler: wgpu::Sampler,

    globals: wgpu::Buffer,
    weights: wgpu::Buffer,
    resolved: wgpu::Buffer,
    sim_params: wgpu::Buffer,
    temporal_params: wgpu::Buffer,
    composite_params: wgpu::Buffer,
    fallback_lights: wgpu::Buffer,
    fallback_matrices: wgpu::Buffer,
    fallback_reprojection: wgpu::Buffer,
    /// Stands in for an obstacle buffer no join published (no physics plugin).
    fallback_obstacles: wgpu::Buffer,
    fallback_shadow: wgpu::TextureView,
    /// Stands in for the simulation's density until a volume simulates.
    fallback_density: wgpu::TextureView,

    cache: GpuCache,
    shapes: ShapeCache,
    keys: KeyReadback,
    liveness: helio_core::SceneBufferLiveness,
    /// The simulated volumes' density grids, made when one goes live and
    /// remade when the resolution or the band count outgrows them.
    sim_textures: Option<SimTextures>,
    /// The liquid volumes' particle simulation (None while no volume is a
    /// liquid).
    liquid: Option<liquid::Liquid>,
    /// Whether any live volume row asks for simulation (the key readback's).
    simulating: bool,
    sim_write_idx: usize,
    sim_time: f32,
    targets: Option<Targets>,
    quiet: bool,
    debug_mode: u32,
    write_idx: usize,
    history_valid: bool,
    last_frame: Option<u64>,
    frame: u32,
}

fn entry(
    binding: u32,
    visibility: wgpu::ShaderStages,
    ty: wgpu::BindingType,
) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty,
        count: None,
    }
}

fn buffer_ty(ty: wgpu::BufferBindingType) -> wgpu::BindingType {
    wgpu::BindingType::Buffer {
        ty,
        has_dynamic_offset: false,
        min_binding_size: None,
    }
}

fn texture_ty(
    sample_type: wgpu::TextureSampleType,
    view_dimension: wgpu::TextureViewDimension,
) -> wgpu::BindingType {
    wgpu::BindingType::Texture {
        sample_type,
        view_dimension,
        multisampled: false,
    }
}

fn storage_texture_ty() -> wgpu::BindingType {
    wgpu::BindingType::StorageTexture {
        access: wgpu::StorageTextureAccess::WriteOnly,
        format: FORMAT,
        view_dimension: wgpu::TextureViewDimension::D2,
    }
}

fn buffer(
    device: &wgpu::Device,
    label: &str,
    size: u64,
    usage: wgpu::BufferUsages,
) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size,
        usage,
        mapped_at_creation: false,
    })
}

fn view(t: &wgpu::TextureView) -> wgpu::BindingResource<'_> {
    wgpu::BindingResource::TextureView(t)
}

fn bind(binding: u32, resource: wgpu::BindingResource<'_>) -> wgpu::BindGroupEntry<'_> {
    wgpu::BindGroupEntry { binding, resource }
}

impl NeuralFluidsPass {
    /// The snippets the march's shader reads.
    pub fn march_snippets() -> [helio_core::shader::ShaderSnippet; 6] {
        [
            helio_light_api::LIGHT_LIST_SNIPPET,
            helio_light_api::SHADOW_ATLAS_SNIPPET,
            helio_light_api::SHADOW_LOOKUP_SNIPPET,
            helio_light_api::SHADOW_VISIBILITY_SNIPPET,
            crate::MLP_SNIPPET,
            crate::VOLUME_ROW_SNIPPET,
        ]
    }

    pub fn new(
        device: &wgpu::Device,
        format: wgpu::TextureFormat,
        settings: NeuralFluidsSettings,
        has_reprojection: bool,
    ) -> Self {
        use wgpu::BufferBindingType::{Storage, Uniform};
        let compute = wgpu::ShaderStages::COMPUTE;
        let frag = wgpu::ShaderStages::FRAGMENT;
        let ro = buffer_ty(Storage { read_only: true });
        let rw = buffer_ty(Storage { read_only: false });
        let uniform = buffer_ty(Uniform);
        let float = |filterable| wgpu::TextureSampleType::Float { filterable };
        let depth = wgpu::TextureSampleType::Depth;
        let d2 = wgpu::TextureViewDimension::D2;
        let filtering = wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering);

        let layout = |label: &str, entries: &[wgpu::BindGroupLayoutEntry]| {
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some(label),
                entries,
            })
        };
        let pipeline_layout = |bgl: &wgpu::BindGroupLayout| {
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("Neural Fluids PL"),
                bind_group_layouts: &[Some(bgl)],
                immediate_size: 0,
            })
        };
        let pipeline = |module: &wgpu::ShaderModule,
                        layout: &wgpu::PipelineLayout,
                        label: &str,
                        entry: &str| {
            helio_core::shader::create_compute_pipeline(
                device,
                wgpu::ComputePipelineDescriptor {
                    label: Some(label),
                    layout: Some(layout),
                    module,
                    entry_point: Some(entry),
                    compilation_options: Default::default(),
                    cache: None,
                },
            )
        };

        let march_shader = helio_core::shader::module_with(
            device,
            "Neural Fluids March",
            helio_core::include_wgsl!("../shaders/neural_fluids_march.wgsl"),
            &Self::march_snippets(),
        );
        let march_layout = layout(
            "Neural Fluids March BGL",
            &[
                entry(0, compute, ro),
                entry(1, compute, uniform),
                entry(2, compute, uniform),
                entry(3, compute, ro),
                entry(4, compute, ro),
                entry(
                    5,
                    compute,
                    texture_ty(depth, wgpu::TextureViewDimension::D2Array),
                ),
                entry(
                    6,
                    compute,
                    texture_ty(depth, wgpu::TextureViewDimension::D2Array),
                ),
                entry(
                    7,
                    compute,
                    wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Comparison),
                ),
                entry(8, compute, texture_ty(depth, d2)),
                entry(9, compute, ro),
                entry(10, compute, rw),
                entry(
                    11,
                    compute,
                    texture_ty(float(true), wgpu::TextureViewDimension::D3),
                ),
                entry(12, compute, filtering),
                entry(13, compute, storage_texture_ty()),
                entry(14, compute, storage_texture_ty()),
                entry(
                    15,
                    compute,
                    texture_ty(float(true), wgpu::TextureViewDimension::D3),
                ),
            ],
        );
        let march_pl = pipeline_layout(&march_layout);
        let resolve_pipeline =
            pipeline(&march_shader, &march_pl, "Neural Fluids Resolve", "cs_resolve");
        let march_pipeline = pipeline(&march_shader, &march_pl, "Neural Fluids March", "cs_march");

        // The simulation: the volume rows and the placed obstacle rows in,
        // last frame's density band out, this frame's into the other texture.
        let sim_shader = helio_core::shader::module_with(
            device,
            "Neural Fluids Sim",
            helio_core::include_wgsl!("../shaders/neural_fluids_sim.wgsl"),
            &[crate::VOLUME_ROW_SNIPPET],
        );
        let sim_layout = layout(
            "Neural Fluids Sim BGL",
            &[
                entry(0, compute, uniform),
                entry(1, compute, ro),
                entry(2, compute, ro),
                entry(
                    3,
                    compute,
                    texture_ty(float(true), wgpu::TextureViewDimension::D3),
                ),
                entry(4, compute, filtering),
                entry(5, compute, wgpu::BindingType::StorageTexture {
                    access: wgpu::StorageTextureAccess::WriteOnly,
                    format: wgpu::TextureFormat::Rgba16Float,
                    view_dimension: wgpu::TextureViewDimension::D3,
                }),
            ],
        );
        let sim_pipeline = pipeline(
            &sim_shader,
            &pipeline_layout(&sim_layout),
            "Neural Fluids Sim",
            "cs_simulate",
        );

        let temporal_shader = helio_core::shader::module_with(
            device,
            "Neural Fluids Temporal",
            helio_core::include_wgsl!("../shaders/neural_fluids_temporal.wgsl"),
            &[history::SNIPPET],
        );
        let temporal_layout = layout(
            "Neural Fluids Temporal BGL",
            &[
                entry(0, compute, ro),
                entry(1, compute, uniform),
                entry(2, compute, uniform),
                entry(3, compute, texture_ty(float(false), d2)),
                entry(4, compute, texture_ty(float(false), d2)),
                entry(5, compute, texture_ty(float(true), d2)),
                entry(6, compute, filtering),
                entry(7, compute, storage_texture_ty()),
            ],
        );
        let temporal_pipeline = pipeline(
            &temporal_shader,
            &pipeline_layout(&temporal_layout),
            "Neural Fluids Temporal",
            "cs_temporal",
        );

        let composite_shader = helio_core::shader::module_with(
            device,
            "Neural Fluids Composite",
            helio_core::include_wgsl!("../shaders/neural_fluids_composite.wgsl"),
            &[],
        );
        let composite_layout = layout(
            "Neural Fluids Composite BGL",
            &[
                entry(0, frag, ro),
                entry(1, frag, uniform),
                entry(2, frag, texture_ty(float(false), d2)),
                entry(3, frag, texture_ty(depth, d2)),
                entry(4, frag, texture_ty(float(false), d2)),
                entry(5, frag, texture_ty(float(false), d2)),
            ],
        );
        let composite_pipeline = helio_core::shader::create_render_pipeline(
            device,
            wgpu::RenderPipelineDescriptor {
                label: Some("Neural Fluids Composite"),
                layout: Some(&pipeline_layout(&composite_layout)),
                vertex: wgpu::VertexState {
                    module: &composite_shader,
                    entry_point: Some("vs_fullscreen"),
                    buffers: &[],
                    compilation_options: Default::default(),
                },
                fragment: Some(wgpu::FragmentState {
                    module: &composite_shader,
                    entry_point: Some("fs_composite"),
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format,
                        blend: None,
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                }),
                primitive: wgpu::PrimitiveState::default(),
                depth_stencil: None,
                multisample: wgpu::MultisampleState::default(),
                multiview_mask: None,
                cache: None,
            },
        );

        let shadow_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("Neural Fluids Shadow Sampler"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            compare: Some(wgpu::CompareFunction::LessEqual),
            ..Default::default()
        });
        let linear_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("Neural Fluids Linear Sampler"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });

        let storage = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST;
        let uniform_usage = wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST;
        let parsed = MlpWeights::from_bytes(WEIGHTS_FILE).expect("the shipped weights.bin");
        let weights = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Neural Fluids Weights"),
            size: std::mem::size_of::<MlpWeights>() as u64,
            usage: wgpu::BufferUsages::UNIFORM,
            mapped_at_creation: true,
        });
        weights
            .slice(..)
            .get_mapped_range_mut()
            .expect("mapped at creation")
            .copy_from_slice(bytemuck::bytes_of(&parsed));
        weights.unmap();
        // Stands in for an atlas no shadow pass publishes: the march treats a
        // 1x1 atlas as lit everywhere and never samples it.
        let fallback_shadow = device
            .create_texture(&wgpu::TextureDescriptor {
                label: Some("Neural Fluids Empty Shadow Atlas"),
                size: wgpu::Extent3d {
                    width: 1,
                    height: 1,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Depth32Float,
                usage: wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            })
            .create_view(&wgpu::TextureViewDescriptor {
                dimension: Some(wgpu::TextureViewDimension::D2Array),
                ..Default::default()
            });
        // Stands in for the simulation's density and for an obstacle buffer no
        // join published: 1x1x1 of zeros, which reads as no medium and no wall.
        let empty_3d = |label: &str, format: wgpu::TextureFormat| {
            device
                .create_texture(&wgpu::TextureDescriptor {
                    label: Some(label),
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
                })
                .create_view(&Default::default())
        };
        let fallback_density = empty_3d("Neural Fluids Empty Density", FORMAT);

        Self {
            settings,
            input: helio_frame_api::color::SCENE_COLOR,
            alias: None,
            format,
            has_reprojection,
            resolve_pipeline,
            march_pipeline,
            march_layout,
            sim_pipeline,
            sim_layout,
            temporal_pipeline,
            temporal_layout,
            composite_pipeline,
            composite_layout,
            shadow_sampler,
            linear_sampler,
            globals: buffer(
                device,
                "Neural Fluids Globals",
                std::mem::size_of::<Globals>() as u64,
                uniform_usage,
            ),
            weights,
            resolved: buffer(
                device,
                "Neural Fluids Resolved",
                RESOLVED_BYTES,
                wgpu::BufferUsages::STORAGE,
            ),
            sim_params: buffer(device, "Neural Fluids Sim Params", 64, uniform_usage),
            temporal_params: buffer(device, "Neural Fluids Temporal Params", 16, uniform_usage),
            composite_params: buffer(device, "Neural Fluids Composite Params", 16, uniform_usage),
            fallback_lights: buffer(device, "Neural Fluids No Lights", 128, storage),
            fallback_matrices: buffer(device, "Neural Fluids No Shadow Matrices", 96, storage),
            fallback_reprojection: buffer(
                device,
                "Neural Fluids No Reprojection",
                history::HistoryReprojection::BYTES,
                uniform_usage,
            ),
            // One zeroed obstacle row: an unplaced row pushes nothing.
            fallback_obstacles: buffer(device, "Neural Fluids No Obstacles", 80, storage),
            fallback_shadow,
            fallback_density,
            cache: GpuCache::new(),
            shapes: ShapeCache::default(),
            keys: KeyReadback::new(),
            liveness: helio_core::SceneBufferLiveness::default(),
            sim_textures: None,
            simulating: false,
            liquid: None,
            sim_write_idx: 0,
            sim_time: 0.0,
            targets: None,
            quiet: true,
            debug_mode: 0,
            write_idx: 0,
            history_valid: false,
            last_frame: None,
            frame: 0,
        }
    }

    /// The colour image the fog composites over, and what it aliases.
    pub fn with_color_input(mut self, input: &'static str, alias: Option<&'static str>) -> Self {
        self.input = input;
        self.alias = alias;
        self
    }

    /// Whether the pass is passing its input through (nothing holds fog).
    pub fn is_quiet(&self) -> bool {
        self.quiet
    }

    fn pass_through<'a>(
        &self,
        resources: &helio_core::ResourceRegistry<'a>,
    ) -> Option<&'a wgpu::TextureView> {
        if !self.quiet {
            return None;
        }
        let input = resources.get::<&wgpu::TextureView>(ResourceKey::new(self.input))?;
        let target = resources.get::<&wgpu::TextureView>(ResourceKey::new(NEURAL_FLUIDS_HDR))?;
        let (i, t) = (input.texture(), target.texture());
        let compatible = i.format() == t.format()
            && i.size() == t.size()
            && i.sample_count() == t.sample_count()
            && i.usage().contains(wgpu::TextureUsages::RENDER_ATTACHMENT);
        compatible.then_some(input)
    }

    fn ensure_targets(&mut self, device: &wgpu::Device, full: [u32; 2]) {
        let low = full.map(|v| v.div_ceil(self.settings.divisor.max(1)).max(1));
        if self
            .targets
            .as_ref()
            .is_some_and(|t| t.low == low && t.full == full)
        {
            return;
        }
        let texture = |label: &str| {
            device
                .create_texture(&wgpu::TextureDescriptor {
                    label: Some(label),
                    size: wgpu::Extent3d {
                        width: low[0],
                        height: low[1],
                        depth_or_array_layers: 1,
                    },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: FORMAT,
                    usage: wgpu::TextureUsages::TEXTURE_BINDING
                        | wgpu::TextureUsages::STORAGE_BINDING,
                    view_formats: &[],
                })
                .create_view(&Default::default())
        };
        self.targets = Some(Targets {
            low,
            full,
            scatter: texture("Neural Fluids Scatter"),
            info: texture("Neural Fluids Info"),
            history: [
                texture("Neural Fluids History 0"),
                texture("Neural Fluids History 1"),
            ],
        });
        self.history_valid = false;
    }

    /// The simulation's density grids at the settings' resolution, made or
    /// remade (and zeroed) when they do not exist yet or outgrew them.
    fn ensure_sim_textures(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) {
        let side = self.settings.sim_side.clamp(8, 256);
        // Bands grow with the highest simulated row; a band is a row index.
        let bands = self
            .keys
            .keys
            .iter()
            .rposition(|&k| k == SIMULATED_SHAPE_KEY || k == LIQUID_SHAPE_KEY)
            .map_or(1, |row| (row + 1).min(MAX_SIM_VOLUMES as usize))
            as u32;
        if let Some(textures) = self.sim_textures.as_ref() {
            if textures.side == side && textures.bands >= bands {
                return;
            }
        }
        let make = |label: &str| {
            device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d {
                    width: side,
                    height: side,
                    depth_or_array_layers: side * bands,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D3,
                format: FORMAT,
                // COPY_DST: the zeroed buffer that empties a fresh grid.
                // COPY_SRC: reading the density back (tests, debug views).
                usage: wgpu::TextureUsages::TEXTURE_BINDING
                    | wgpu::TextureUsages::STORAGE_BINDING
                    | wgpu::TextureUsages::COPY_DST
                    | wgpu::TextureUsages::COPY_SRC,
                view_formats: &[],
            })
        };
        let read = make("Neural Fluids Sim Density Read");
        let write = make("Neural Fluids Sim Density Write");
        // Both start empty: the first step advects nothing into a fresh grid.
        // A zeroed buffer copied over both (the device need not have the
        // clear-texture feature); wgpu keeps it alive until the copy runs.
        let row_bytes = side * 8;
        let zeros = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Neural Fluids Sim Density Zeros"),
            size: u64::from(row_bytes) * u64::from(side) * u64::from(side) * u64::from(bands),
            usage: wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&Default::default());
        for texture in [&read, &write] {
            encoder.copy_buffer_to_texture(
                wgpu::TexelCopyBufferInfo {
                    buffer: &zeros,
                    layout: wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(row_bytes),
                        rows_per_image: Some(side),
                    },
                },
                wgpu::TexelCopyTextureInfo {
                    texture,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                wgpu::Extent3d {
                    width: side,
                    height: side,
                    depth_or_array_layers: side * bands,
                },
            );
        }
        queue.submit([encoder.finish()]);
        let views = [
            read.create_view(&Default::default()),
            write.create_view(&Default::default()),
        ];
        self.sim_textures = Some(SimTextures {
            side,
            bands,
            textures: [read, write],
            views,
        });
        self.sim_write_idx = 0;
    }

    /// The simulation's density texture as written most recently, for tests
    /// and debug views. `None` until a volume simulates.
    pub fn sim_density(&self) -> Option<&wgpu::Texture> {
        let textures = self.sim_textures.as_ref()?;
        Some(textures.latest(self.sim_write_idx))
    }
}

impl RenderPass for NeuralFluidsPass {
    fn name(&self) -> &'static str {
        "NeuralFluids"
    }

    fn scene_buffers(&self) -> &'static [&'static str] {
        &[
            helio_light_api::LIGHT_LIST,
            NEURAL_FLUIDS_VOLUMES,
            NEURAL_FLUIDS_OBSTACLES,
        ]
    }

    fn reads(&self) -> &'static [&'static str] {
        let mut reads = vec![
            self.input,
            gbuffer::DEPTH,
            helio_light_api::SHADOW_ATLAS,
            helio_light_api::STATIC_SHADOW_ATLAS,
            helio_light_api::SHADOW_MATRICES,
        ];
        reads.extend(self.alias);
        helio_frame_api::static_names(&reads)
    }

    fn writes(&self) -> &'static [&'static str] {
        &[NEURAL_FLUIDS_HDR]
    }

    fn debug_views(&self) -> &'static [DebugViewDescriptor] {
        &DEBUG_VIEWS
    }

    fn debug_view_category(&self, _debug_mode: u32) -> &'static str {
        "Neural Fluids"
    }

    fn set_debug_mode(&mut self, mode: u32) {
        self.debug_mode = mode;
    }

    fn declare_frame_demands(
        &mut self,
        _ctx: &PrepareContext,
        demands: &mut helio_core::FrameDemands,
    ) {
        if !self.quiet {
            demands.demand(helio_light_api::SUN_SHADOW_MAPS);
        }
    }

    fn declare_resources(&self, builder: &mut ResourceBuilder) {
        builder.read(self.input);
        if let Some(alias) = self.alias {
            builder.read(alias);
        }
        if self.has_reprojection {
            builder.read(history::REPROJECTION);
        }
        builder.write_color_raw(NEURAL_FLUIDS_HDR, self.format, ResourceSize::MatchSurface);
        // While quiet, the input's view is published as the output.
        builder.publish_alias(self.input, NEURAL_FLUIDS_HDR);
    }

    fn prepare(&mut self, ctx: &PrepareContext) -> HelioResult<()> {
        let rows = ctx.scene_buffers.get(BufferKey::of(NEURAL_FLUIDS_VOLUMES));
        self.liveness.update(ctx.device, ctx.queue, rows);
        let live = rows.is_some_and(|handle| self.liveness.maybe_live(handle));
        self.keys
            .update(ctx.device, ctx.queue, rows.filter(|_| live));
        self.shapes.update(ctx.device, ctx.queue, &self.keys.keys);
        // A simulated volume needs no atlas shape: its density comes from the
        // simulation's texture. Nothing to draw until a volume is live and
        // either its shape or the simulation is ready.
        self.simulating =
            live && (self.keys.keys.contains(&SIMULATED_SHAPE_KEY)
                || self.keys.keys.contains(&LIQUID_SHAPE_KEY));
        if self.simulating {
            self.ensure_sim_textures(ctx.device, ctx.queue);
        }
        let atlas_ready = self.shapes.atlas().is_some();
        self.quiet = !live || (!atlas_ready && !self.simulating);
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

    fn publish<'a>(&self, frame: &mut helio_core::ResourceRegistry<'a>) {
        if let Some(input) = self.pass_through(frame) {
            frame.route_named_texture(NEURAL_FLUIDS_HDR, input, "NeuralFluids");
        }
    }

    fn on_resize(&mut self, _device: &wgpu::Device, _size: helio_core::RenderSize) {
        self.history_valid = false;
    }

    fn execute(&mut self, ctx: &mut PassContext) -> HelioResult<()> {
        if self.pass_through(ctx.registry).is_some() {
            return Ok(());
        }
        let device = ctx.device;
        let size = ctx.depth.texture().size();
        self.ensure_targets(device, [size.width, size.height]);

        let registry = ctx.registry;
        let input: &wgpu::TextureView = registry
            .read(ResourceKey::new(self.input), "NeuralFluids")
            .ok_or_else(|| {
                helio_core::Error::InvalidPassConfig(format!(
                    "NeuralFluidsPass requires published {} input",
                    self.input
                ))
            })?;
        let target: &wgpu::TextureView = registry
            .get(ResourceKey::new(NEURAL_FLUIDS_HDR))
            .ok_or_else(|| {
                helio_core::Error::InvalidPassConfig("NeuralFluidsPass has no output".into())
            })?;

        // No shape ready yet (only reached when the input cannot be aliased):
        // one empty atlas, so only simulated volumes find a medium.
        const NO_KEYS: [u32; 0] = [];
        let (atlas, keys): (&wgpu::TextureView, &[u32]) = match self.shapes.atlas() {
            Some(pair) => pair,
            None if !self.simulating => return Ok(()),
            None => (&self.fallback_density, &NO_KEYS),
        };
        let mut slot_keys = [0u32; MAX_SHAPES as usize];
        slot_keys[..keys.len()].copy_from_slice(keys);
        let slots = keys.len() as u32;
        let targets = self.targets.as_ref().expect("made above");
        let (low, full) = (targets.low, targets.full);

        // History is good only for the frame right after one this pass drew.
        if self.last_frame.is_none_or(|f| f + 1 != ctx.frame_num) {
            self.history_valid = false;
        }
        self.last_frame = Some(ctx.frame_num);
        self.frame = self.frame.wrapping_add(1);
        let write_idx = self.write_idx ^ 1;
        let read_idx = 1 - write_idx;

        ctx.queue.write_buffer(
            &self.globals,
            0,
            bytemuck::bytes_of(&Globals {
                slot_keys,
                low_size: low,
                full_size: full,
                frame: self.frame,
                steps: self.settings.steps,
                ms_interval: self.settings.ms_interval,
                local_lights: u32::from(self.settings.local_lights),
                atlas_side: SHAPE_SIDE,
                atlas_slots: slots,
                sim_side: self
                    .sim_textures
                    .as_ref()
                    .map_or(0, |t| t.side),
                sim_bands: self.sim_textures.as_ref().map_or(0, |t| t.bands),
                _pad: [0; 4],
            }),
        );
        ctx.queue.write_buffer(
            &self.temporal_params,
            0,
            bytemuck::bytes_of(&TemporalParams {
                blend: self.settings.temporal_blend,
                valid: u32::from(self.history_valid),
                low_size: low,
            }),
        );
        ctx.queue.write_buffer(
            &self.composite_params,
            0,
            bytemuck::bytes_of(&CompositeParams {
                low_size: low,
                debug_view: debug_view_of(self.debug_mode),
                _pad: 0,
            }),
        );

        let shadow_atlas = registry
            .get(ResourceKey::new(helio_light_api::SHADOW_ATLAS))
            .unwrap_or(&self.fallback_shadow);
        let static_atlas = registry
            .get(ResourceKey::new(helio_light_api::STATIC_SHADOW_ATLAS))
            .unwrap_or(&self.fallback_shadow);
        let matrices = registry
            .get::<helio_light_api::ShadowMatricesFrameData<'_>>(helio_light_api::shadow_matrices())
            .map(|s| s.shadow_matrices)
            .unwrap_or(&self.fallback_matrices);
        let reprojection = registry
            .buffer_binding(history::REPROJECTION)
            .unwrap_or(&self.fallback_reprojection);
        let lights = ctx
            .scene_buffers
            .get(BufferKey::of(helio_light_api::LIGHT_LIST))
            .map(|h| h.buffer.clone())
            .unwrap_or_else(|| self.fallback_lights.clone());
        let Some(rows) = ctx
            .scene_buffers
            .get(BufferKey::of(NEURAL_FLUIDS_VOLUMES))
            .map(|h| h.buffer.clone())
        else {
            return Ok(());
        };
        // The colliders' placed obstacle rows; with no physics plugin the join
        // publishes an empty table, and without even that one zeroed row.
        let obstacles = ctx
            .scene_buffers
            .get(BufferKey::of(NEURAL_FLUIDS_OBSTACLES))
            .map(|h| h.buffer.clone())
            .unwrap_or_else(|| self.fallback_obstacles.clone());

        self.cache.end_frame();
        let group = |layout: &wgpu::BindGroupLayout, entries: &[wgpu::BindGroupEntry<'_>]| {
            self.cache.bind_group(
                device,
                &wgpu::BindGroupDescriptor {
                    label: Some("Neural Fluids"),
                    layout,
                    entries,
                },
            )
        };
        // The simulation steps before the march reads what it wrote: last
        // frame's density in, this frame's into the other texture of the pair.
        let sim_density = if self.simulating {
            let Some(textures) = self.sim_textures.as_ref() else {
                return Ok(());
            };
            let (side, bands) = (textures.side, textures.bands);
            let next = self.sim_write_idx ^ 1;
            self.sim_write_idx = next;
            let (read_view, write_view) = textures.pair(next);
            // A fixed step: the fog evolves at one rate whatever the frame
            // rate is, and a slow frame never takes an oversized advection.
            let dt = SIM_DT;
            self.sim_time += dt;
            let yaw = self.settings.wind_yaw_deg.to_radians();
            ctx.queue.write_buffer(
                &self.sim_params,
                0,
                bytemuck::bytes_of(&SimParams {
                    side,
                    bands,
                    dt,
                    time: self.sim_time,
                    wind: [yaw.cos(), 0.0, yaw.sin(), self.settings.wind_speed],
                    turbulence: self.settings.turbulence,
                    dissipation: self.settings.dissipation,
                    inflow: 1.0,
                    frame: self.frame,
                    _pad: [0; 4],
                }),
            );
            let sim_group = group(
                &self.sim_layout,
                &[
                    bind(0, self.sim_params.as_entire_binding()),
                    bind(1, rows.as_entire_binding()),
                    bind(2, obstacles.as_entire_binding()),
                    bind(3, view(read_view)),
                    bind(4, wgpu::BindingResource::Sampler(&self.linear_sampler)),
                    bind(5, view(write_view)),
                ],
            );
            {
                let mut cmds = ctx.graphics_cmds();
                let mut pass = cmds.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("Neural Fluids Sim"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&self.sim_pipeline);
                pass.set_bind_group(0, &sim_group, &[]);
                let tiles = side.div_ceil(4);
                pass.dispatch_workgroups(tiles, tiles, (bands * side).div_ceil(4));
            }
            // The liquid volumes: their particles step into the same write
            // texture (the march reads a liquid row's band like a simulated
            // one's). The bind groups are made against the textures in their
            // array order, so the parity is this frame's write index.
            let liquid_bands: Vec<u32> = self
                .keys
                .keys
                .iter()
                .enumerate()
                .filter(|(_, k)| **k == LIQUID_SHAPE_KEY)
                .map(|(i, _)| i as u32)
                .filter(|&i| (i as usize) < bands as usize)
                .collect();
            if !liquid_bands.is_empty() {
                let textures = self.sim_textures.as_ref().expect("sim textures");
                liquid::ensure(
                    &mut self.liquid,
                    device,
                    side,
                    bands,
                    &liquid_bands,
                    self.settings.liquid_particles,
                    self.settings.liquid_radius,
                    &rows,
                    &obstacles,
                    [textures.views[0].clone(), textures.views[1].clone()],
                );
                liquid::step(
                    &mut self.liquid,
                    device,
                    ctx.queue,
                    SIM_DT,
                    self.settings.liquid_viscosity,
                    self.settings.liquid_radius,
                    1.0,
                    next,
                    side,
                    bands,
                );
            }
            Some(write_view.clone())
        } else {
            None
        };

        let march_group = group(
            &self.march_layout,
            &[
                bind(0, ctx.camera.as_entire_binding()),
                bind(1, self.globals.as_entire_binding()),
                bind(2, self.weights.as_entire_binding()),
                bind(3, lights.as_entire_binding()),
                bind(4, matrices.as_entire_binding()),
                bind(5, view(shadow_atlas)),
                bind(6, view(static_atlas)),
                bind(7, wgpu::BindingResource::Sampler(&self.shadow_sampler)),
                bind(8, view(ctx.depth)),
                bind(9, rows.as_entire_binding()),
                bind(10, self.resolved.as_entire_binding()),
                bind(11, view(atlas)),
                bind(12, wgpu::BindingResource::Sampler(&self.linear_sampler)),
                bind(13, view(&targets.scatter)),
                bind(14, view(&targets.info)),
                bind(
                    15,
                    sim_density.as_ref().map_or(view(&self.fallback_density), view),
                ),
            ],
        );
        let temporal_group = group(
            &self.temporal_layout,
            &[
                bind(0, ctx.camera.as_entire_binding()),
                bind(1, self.temporal_params.as_entire_binding()),
                bind(2, reprojection.as_entire_binding()),
                bind(3, view(&targets.scatter)),
                bind(4, view(&targets.info)),
                bind(5, view(&targets.history[read_idx])),
                bind(6, wgpu::BindingResource::Sampler(&self.linear_sampler)),
                bind(7, view(&targets.history[write_idx])),
            ],
        );
        let composite_group = group(
            &self.composite_layout,
            &[
                bind(0, ctx.camera.as_entire_binding()),
                bind(1, self.composite_params.as_entire_binding()),
                bind(2, view(input)),
                bind(3, view(ctx.depth)),
                bind(4, view(&targets.history[write_idx])),
                bind(5, view(&targets.info)),
            ],
        );

        let mut cmds = ctx.graphics_cmds();
        let mut compute = |label: &str,
                           pipeline: &wgpu::ComputePipeline,
                           group: &wgpu::BindGroup,
                           x: u32,
                           y: u32| {
            let mut pass = cmds.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some(label),
                timestamp_writes: None,
            });
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, group, &[]);
            pass.dispatch_workgroups(x, y, 1);
        };
        compute(
            "Neural Fluids Resolve",
            &self.resolve_pipeline,
            &march_group,
            1,
            1,
        );
        let (gx, gy) = (low[0].div_ceil(8), low[1].div_ceil(8));
        compute(
            "Neural Fluids March",
            &self.march_pipeline,
            &march_group,
            gx,
            gy,
        );
        compute(
            "Neural Fluids Temporal",
            &self.temporal_pipeline,
            &temporal_group,
            gx,
            gy,
        );
        {
            let mut pass = cmds.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("Neural Fluids Composite"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: target,
                    resolve_target: None,
                    depth_slice: None,
                    // Every pixel is written by the full-screen triangle.
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&self.composite_pipeline);
            pass.set_bind_group(0, &composite_group, &[]);
            pass.draw(0..3, 0..1);
        }
        drop(cmds);
        self.write_idx = write_idx;
        self.history_valid = true;
        Ok(())
    }
}
