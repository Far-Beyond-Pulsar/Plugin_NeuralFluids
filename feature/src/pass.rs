//! The neural fluids pass: resolve, march, temporal and composite in one node.
//!
//! Per frame, on the graphics stream:
//! 0. The simulated and liquid volumes' steps and their bands of the density
//!    texture ([`crate::sim`]).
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
use helio_mesh_api::{OccluderAlpha, RayOccluders};
use pulsar_scenedb::gpu::{BufferHandle, BufferKey};

use crate::shapes::ShapeCache;
use crate::sim::Simulations;
use crate::weights::MlpWeights;
use crate::{
    NeuralFluidsSettings, NeuralFluidsVolumeRow, LIQUID_SHAPE_KEY, MAX_SHAPES, NEURAL_FLUIDS_HDR,
    NEURAL_FLUIDS_OBSTACLES, NEURAL_FLUIDS_VOLUMES, SHAPE_SIDE, SIMULATED_SHAPE_KEY,
};

/// The first of the neural fluids debug views' modes.
pub const DEBUG_VIEW_FIRST: u32 = 430;

pub const DEBUG_VIEWS: [DebugViewDescriptor; 2] = [
    DebugViewDescriptor {
        name: "Neural Fluids: Scatter",
        debug_mode: DEBUG_VIEW_FIRST,
        description: "The light the fluid scatters and emits, on black",
    },
    DebugViewDescriptor {
        name: "Neural Fluids: Transmittance",
        debug_mode: DEBUG_VIEW_FIRST + 1,
        description: "How much of the picture the fluid lets through (white: all)",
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
/// `Resolved` in the march shader: four words, 64 counts, 256 light indices.
const RESOLVED_BYTES: u64 = (4 + 64 + 256) * 4;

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

pub struct NeuralFluidsPass {
    settings: NeuralFluidsSettings,
    input: &'static str,
    alias: Option<&'static str>,
    format: wgpu::TextureFormat,
    has_reprojection: bool,

    resolve_pipeline: wgpu::ComputePipeline,
    march_pipeline: wgpu::ComputePipeline,
    march_layout: wgpu::BindGroupLayout,
    temporal_pipeline: wgpu::ComputePipeline,
    temporal_layout: wgpu::BindGroupLayout,
    composite_pipeline: wgpu::RenderPipeline,
    composite_layout: wgpu::BindGroupLayout,
    /// What the march's rays meet, where they cut its lights
    /// ([`Self::traced`]); without, the shadow maps do.
    occluders: Option<Box<RayOccluders>>,
    shadow_sampler: wgpu::Sampler,
    linear_sampler: wgpu::Sampler,

    globals: wgpu::Buffer,
    weights: wgpu::Buffer,
    resolved: wgpu::Buffer,
    temporal_params: wgpu::Buffer,
    composite_params: wgpu::Buffer,
    fallback_lights: wgpu::Buffer,
    fallback_matrices: wgpu::Buffer,
    fallback_reprojection: wgpu::Buffer,
    fallback_shadow: wgpu::TextureView,
    /// Stands in for the simulation's density until a volume simulates.
    fallback_density: wgpu::TextureView,

    cache: GpuCache,
    shapes: ShapeCache,
    /// The volume rows, read back without waiting (their shape keys for the
    /// atlas, the simulated ones' authoring and boxes for the solvers).
    volumes: RowReadback<NeuralFluidsVolumeRow>,
    /// The shape keys of the live rows (from `volumes`).
    keys: Vec<u32>,
    keys_generation: u64,
    liveness: helio_core::SceneBufferLiveness,
    /// The simulated and liquid volumes' solvers and their density bands.
    sims: Simulations,
    /// Whether any live volume row asks for simulation (the readback's).
    simulating: bool,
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

/// The bind group of what the march's rays meet.
const OCCLUDERS_GROUP: u32 = 1;

/// `shadowed` from the shadow maps, and by rays.
const MAPS_SNIPPET: helio_core::shader::ShaderSnippet = helio_core::wgsl_snippet!(
    "//!use neural_fluids_shadows",
    "../shaders/neural_fluids_shadow_maps.wgsl"
);
const RAYS_SNIPPET: helio_core::shader::ShaderSnippet = helio_core::wgsl_snippet!(
    "//!use neural_fluids_shadows",
    "../shaders/neural_fluids_shadow_rays.wgsl"
);

/// The march with its shadows traced ([`NeuralFluidsPass::traced_march_snippets`]):
/// the one march shader, declaring what the rays meet, on a device whose
/// material textures are bound as `binding`.
pub(crate) fn traced_march_source(binding: helio_mats::MaterialBindingConfig) -> String {
    format!(
        "enable wgpu_ray_query;\n{}//!use light_rays\n{}\n{}",
        helio_mats::vg_alpha::module_header(binding),
        RayOccluders::bindings_wgsl(binding, OccluderAlpha::OwnTable, OCCLUDERS_GROUP),
        crate::MARCH_SHADER,
    )
}

impl NeuralFluidsPass {
    /// The snippets the march's shader reads, its lights cut by the shadow
    /// maps.
    pub fn march_snippets() -> [helio_core::shader::ShaderSnippet; 7] {
        [
            helio_light_api::LIGHT_LIST_SNIPPET,
            helio_light_api::SHADOW_ATLAS_SNIPPET,
            helio_light_api::SHADOW_LOOKUP_SNIPPET,
            helio_light_api::SHADOW_VISIBILITY_SNIPPET,
            crate::MLP_SNIPPET,
            crate::VOLUME_ROW_SNIPPET,
            MAPS_SNIPPET,
        ]
    }

    /// The snippets of the march that traces its shadows
    /// ([`traced_march_source`]).
    pub(crate) fn traced_march_snippets() -> Vec<helio_core::shader::ShaderSnippet> {
        let mut snippets = helio_mesh_api::RAY_OCCLUDER_SNIPPETS.to_vec();
        snippets.extend([
            helio_light_api::LIGHT_LIST_SNIPPET,
            helio_frame_api::rays::stream::SNIPPET,
            helio_light_api::LIGHT_RAY_SNIPPET,
            crate::MLP_SNIPPET,
            crate::VOLUME_ROW_SNIPPET,
            RAYS_SNIPPET,
        ]);
        snippets
    }

    /// Its lights are cut by the shadow maps the frame publishes.
    pub fn new(
        device: &wgpu::Device,
        format: wgpu::TextureFormat,
        settings: NeuralFluidsSettings,
        has_reprojection: bool,
    ) -> Self {
        Self::build(device, format, settings, has_reprojection, None)
    }

    /// Its lights are cut by rays against the frame's meshes, for a graph that
    /// draws no shadow maps (`helio_light_api::shadows_traced`). The device has
    /// ray queries.
    pub fn traced(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        format: wgpu::TextureFormat,
        settings: NeuralFluidsSettings,
        has_reprojection: bool,
    ) -> Self {
        let occluders = RayOccluders::new(
            device,
            queue,
            wgpu::ShaderStages::COMPUTE,
            OccluderAlpha::OwnTable,
        );
        Self::build(
            device,
            format,
            settings,
            has_reprojection,
            Some(Box::new(occluders)),
        )
    }

    fn build(
        device: &wgpu::Device,
        format: wgpu::TextureFormat,
        settings: NeuralFluidsSettings,
        has_reprojection: bool,
        occluders: Option<Box<RayOccluders>>,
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
        let pipeline_layout = |bgls: &[Option<&wgpu::BindGroupLayout>]| {
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("Neural Fluids PL"),
                bind_group_layouts: bgls,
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

        let march_label = "Neural Fluids March";
        let march_shader = match &occluders {
            None => helio_core::shader::module_with(
                device,
                march_label,
                helio_core::include_wgsl!("../shaders/neural_fluids_march.wgsl"),
                &Self::march_snippets(),
            ),
            Some(_) => helio_core::shader::module_with(
                device,
                march_label,
                &traced_march_source(helio_mats::MaterialBindingConfig::for_device(device)),
                &Self::traced_march_snippets(),
            ),
        };
        let mut march_entries = vec![
            entry(0, compute, ro),
            entry(1, compute, uniform),
            entry(2, compute, uniform),
            entry(3, compute, ro),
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
        ];
        if occluders.is_none() {
            march_entries.extend([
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
            ]);
        }
        let march_layout = layout("Neural Fluids March BGL", &march_entries);
        let mut march_groups = vec![Some(&march_layout)];
        march_groups.extend(occluders.as_ref().map(|rays| Some(rays.layout())));
        let march_pl = pipeline_layout(&march_groups);
        let resolve_pipeline = pipeline(
            &march_shader,
            &march_pl,
            "Neural Fluids Resolve",
            "cs_resolve",
        );
        let march_pipeline = pipeline(&march_shader, &march_pl, "Neural Fluids March", "cs_march");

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
            &pipeline_layout(&[Some(&temporal_layout)]),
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
                layout: Some(&pipeline_layout(&[Some(&composite_layout)])),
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
        // Stands in for the simulation's density: 1x1x1 of zeros, which reads
        // as no medium.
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
            temporal_pipeline,
            temporal_layout,
            composite_pipeline,
            composite_layout,
            occluders,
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
            temporal_params: buffer(device, "Neural Fluids Temporal Params", 16, uniform_usage),
            composite_params: buffer(device, "Neural Fluids Composite Params", 16, uniform_usage),
            // One zeroed light (no scene lights published).
            fallback_lights: buffer(
                device,
                "Neural Fluids No Lights",
                helio_light_api::GPU_LIGHT_BYTES as u64,
                storage,
            ),
            fallback_matrices: buffer(device, "Neural Fluids No Shadow Matrices", 96, storage),
            fallback_reprojection: buffer(
                device,
                "Neural Fluids No Reprojection",
                history::HistoryReprojection::BYTES,
                uniform_usage,
            ),
            fallback_shadow,
            fallback_density,
            cache: GpuCache::new(),
            shapes: ShapeCache::default(),
            volumes: RowReadback::new("Neural Fluids Volume Readback"),
            keys: Vec::new(),
            keys_generation: 0,
            liveness: helio_core::SceneBufferLiveness::default(),
            sims: Simulations::default(),
            simulating: false,
            targets: None,
            quiet: true,
            debug_mode: 0,
            write_idx: 0,
            history_valid: false,
            last_frame: None,
            frame: 0,
        }
    }

    /// The colour image the fluid composites over, and what it aliases.
    pub fn with_color_input(mut self, input: &'static str, alias: Option<&'static str>) -> Self {
        self.input = input;
        self.alias = alias;
        self
    }

    /// Whether the pass is passing its input through (nothing holds fluid).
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
}

impl RenderPass for NeuralFluidsPass {
    fn name(&self) -> &'static str {
        "NeuralFluids"
    }

    fn scene_buffers(&self) -> &'static [&'static str] {
        const SCENE_BUFFERS: &[&str] = &[
            helio_light_api::LIGHT_LIST,
            NEURAL_FLUIDS_VOLUMES,
            NEURAL_FLUIDS_OBSTACLES,
        ];
        if self.occluders.is_none() {
            return SCENE_BUFFERS;
        }
        helio_frame_api::static_names(&[SCENE_BUFFERS, &RayOccluders::SCENE_BUFFERS].concat())
    }

    fn reads(&self) -> &'static [&'static str] {
        let mut reads = vec![self.input, gbuffer::DEPTH];
        if self.occluders.is_none() {
            reads.extend([
                helio_light_api::SHADOW_ATLAS,
                helio_light_api::STATIC_SHADOW_ATLAS,
                helio_light_api::SHADOW_MATRICES,
            ]);
        }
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
        if !self.quiet && self.occluders.is_none() {
            demands.demand(helio_light_api::SUN_SHADOW_MAPS);
        }
    }

    fn declare_resources(&self, builder: &mut ResourceBuilder) {
        if self.occluders.is_some() {
            RayOccluders::declare(builder);
        }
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
        // The row read rides the frame's stream, quiet or not.
        {
            let mut cmds = ctx.graphics_cmds();
            self.volumes.record(&mut cmds);
        }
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
                sim_side: self.sims.band().map_or(0, |(_, side, _)| side),
                sim_bands: self.sims.band().map_or(0, |(_, _, bands)| bands),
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
        let Some(rows_handle) = ctx
            .scene_buffers
            .get(BufferKey::of(NEURAL_FLUIDS_VOLUMES))
            .cloned()
        else {
            return Ok(());
        };
        let rows = rows_handle.buffer.clone();
        // The placed colliders the solvers gather (absent without a producer).
        let colliders = ctx
            .scene_buffers
            .get(BufferKey::of(NEURAL_FLUIDS_OBSTACLES))
            .cloned();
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
        // The simulations step before the march reads their bands.
        if self.simulating {
            let mut cmds = ctx.graphics_cmds();
            self.sims.execute(
                device,
                ctx.queue,
                &mut cmds,
                &rows_handle,
                colliders.as_ref(),
            );
        }
        let sim_density = self
            .simulating
            .then(|| self.sims.band().map(|(view, _, _)| view.clone()))
            .flatten();

        let mut march_entries = vec![
            bind(0, ctx.camera.as_entire_binding()),
            bind(1, self.globals.as_entire_binding()),
            bind(2, self.weights.as_entire_binding()),
            bind(3, lights.as_entire_binding()),
            bind(8, view(ctx.depth)),
            bind(9, rows.as_entire_binding()),
            bind(10, self.resolved.as_entire_binding()),
            bind(11, view(atlas)),
            bind(12, wgpu::BindingResource::Sampler(&self.linear_sampler)),
            bind(13, view(&targets.scatter)),
            bind(14, view(&targets.info)),
            bind(
                15,
                sim_density
                    .as_ref()
                    .map_or(view(&self.fallback_density), view),
            ),
        ];
        if self.occluders.is_none() {
            march_entries.extend([
                bind(4, matrices.as_entire_binding()),
                bind(5, view(shadow_atlas)),
                bind(6, view(static_atlas)),
                bind(7, wgpu::BindingResource::Sampler(&self.shadow_sampler)),
            ]);
        }
        let march_group = group(&self.march_layout, &march_entries);
        let occluders = self.occluders.as_ref().map(|rays| rays.bind_group(ctx));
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
        let mut march_groups = vec![&march_group];
        march_groups.extend(&occluders);
        let mut compute = |label: &str,
                           pipeline: &wgpu::ComputePipeline,
                           groups: &[&wgpu::BindGroup],
                           x: u32,
                           y: u32| {
            let mut pass = cmds.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some(label),
                timestamp_writes: None,
            });
            pass.set_pipeline(pipeline);
            for (index, group) in (0..).zip(groups) {
                pass.set_bind_group(index, *group, &[]);
            }
            pass.dispatch_workgroups(x, y, 1);
        };
        compute(
            "Neural Fluids Resolve",
            &self.resolve_pipeline,
            &march_groups,
            1,
            1,
        );
        let (gx, gy) = (low[0].div_ceil(8), low[1].div_ceil(8));
        compute(
            "Neural Fluids March",
            &self.march_pipeline,
            &march_groups,
            gx,
            gy,
        );
        compute(
            "Neural Fluids Temporal",
            &self.temporal_pipeline,
            &[&temporal_group],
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
