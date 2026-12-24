//! The neural fluids pass: resolve, march and temporal in one node.
//!
//! Per frame, on the graphics stream, over the density that
//! [`crate::NeuralFluidsDensityPass`] made earlier in it:
//! 1. `cs_resolve`: the sun and each volume's local lights.
//! 2. `cs_march` (the reduced grid): scatter and opacity.
//! 3. `cs_temporal`: blended with last frame's, reprojected at the in-scatter
//!    weighted mean distance.
//!
//! The result is a layer of the frame's media ([`NEURAL_FLUIDS_LAYER`],
//! [`NEURAL_FLUIDS_LAYER_INFO`]). While no volume row is live the pass is not
//! part of the frame; while no density is there yet it draws and publishes
//! nothing.

use helio_core::gpu_cache::GpuCache;
use helio_core::graph::{ResourceBuilder, SceneContent};
use helio_core::{PassContext, PrepareContext, RenderPass, ResourceKey, Result as HelioResult};
use helio_frame_api::lighting::sun_transmittance::{self, SunTransmittance};
use helio_frame_api::{air_light, gbuffer, history, media};
use helio_mesh_api::{OccluderAlpha, RayOccluders};
use pulsar_scenedb::gpu::BufferKey;

use crate::density::{DENSITY_BANDS, DENSITY_FRAME, DENSITY_KEYS, DENSITY_SHAPES};
use crate::weights::MlpWeights;
use crate::{
    NeuralFluidsSettings, NEURAL_FLUIDS_LAYER, NEURAL_FLUIDS_LAYER_INFO, NEURAL_FLUIDS_VOLUMES,
};

const WEIGHTS_FILE: &[u8] = include_bytes!("../assets/weights.bin");
const FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
/// `Resolved` in the march shader: four words, 64 counts, 256 light indices.
const RESOLVED_BYTES: u64 = (4 + 64 + 256) * 4;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Globals {
    low_size: [u32; 2],
    full_size: [u32; 2],
    frame: u32,
    steps: u32,
    ms_interval: u32,
    local_lights: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct TemporalParams {
    blend: f32,
    valid: u32,
    low_size: [u32; 2],
}

struct Targets {
    low: [u32; 2],
    full: [u32; 2],
    scatter: wgpu::TextureView,
    info: wgpu::TextureView,
    history: [wgpu::TextureView; 2],
}

pub struct NeuralFluidsPass {
    settings: NeuralFluidsSettings,
    has_reprojection: bool,

    resolve_pipeline: wgpu::ComputePipeline,
    march_pipeline: wgpu::ComputePipeline,
    march_layout: wgpu::BindGroupLayout,
    temporal_pipeline: wgpu::ComputePipeline,
    temporal_layout: wgpu::BindGroupLayout,
    /// What the march's rays meet, where they cut its lights
    /// ([`Self::traced`]); without, the shadow maps do.
    occluders: Option<Box<RayOccluders>>,
    shadow_sampler: wgpu::Sampler,
    linear_sampler: wgpu::Sampler,

    globals: wgpu::Buffer,
    weights: wgpu::Buffer,
    resolved: wgpu::Buffer,
    temporal_params: wgpu::Buffer,
    fallback_lights: wgpu::Buffer,
    fallback_matrices: wgpu::Buffer,
    fallback_reprojection: wgpu::Buffer,
    fallback_shadow: wgpu::TextureView,
    /// What the frame's media take from the sun, if the graph has it, and what
    /// stands in for none.
    sun: Option<SunTransmittance>,
    no_sun: (wgpu::TextureView, wgpu::Buffer),
    /// The frame's volume of the light the air holds, if the graph has one,
    /// and what stands in for none.
    air_light: Option<&'static str>,
    no_air_light: wgpu::TextureView,

    cache: GpuCache,
    targets: Option<Targets>,
    quiet: bool,
    write_idx: usize,
    history_valid: bool,
    last_frame: Option<u64>,
    frame: u32,
}

pub(crate) fn entry(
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

pub(crate) fn buffer_ty(ty: wgpu::BufferBindingType) -> wgpu::BindingType {
    wgpu::BindingType::Buffer {
        ty,
        has_dynamic_offset: false,
        min_binding_size: None,
    }
}

pub(crate) fn texture_ty(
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

pub(crate) fn buffer(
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

pub(crate) fn view(t: &wgpu::TextureView) -> wgpu::BindingResource<'_> {
    wgpu::BindingResource::TextureView(t)
}

pub(crate) fn bind(binding: u32, resource: wgpu::BindingResource<'_>) -> wgpu::BindGroupEntry<'_> {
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
    pub fn march_snippets() -> [helio_core::shader::ShaderSnippet; 11] {
        [
            media::SNIPPET,
            air_light::SNIPPET,
            helio_light_api::LIGHT_LIST_SNIPPET,
            helio_light_api::SHADOW_ATLAS_SNIPPET,
            helio_light_api::SHADOW_LOOKUP_SNIPPET,
            helio_light_api::SHADOW_VISIBILITY_SNIPPET,
            crate::MLP_SNIPPET,
            crate::VOLUME_ROW_SNIPPET,
            crate::DENSITY_SNIPPET,
            sun_transmittance::SNIPPET,
            MAPS_SNIPPET,
        ]
    }

    /// The snippets of the march that traces its shadows
    /// ([`traced_march_source`]).
    pub(crate) fn traced_march_snippets() -> Vec<helio_core::shader::ShaderSnippet> {
        let mut snippets = helio_mesh_api::RAY_OCCLUDER_SNIPPETS.to_vec();
        snippets.extend([
            media::SNIPPET,
            air_light::SNIPPET,
            helio_light_api::LIGHT_LIST_SNIPPET,
            helio_frame_api::rays::stream::SNIPPET,
            helio_light_api::LIGHT_RAY_SNIPPET,
            crate::MLP_SNIPPET,
            crate::VOLUME_ROW_SNIPPET,
            crate::DENSITY_SNIPPET,
            sun_transmittance::SNIPPET,
            RAYS_SNIPPET,
        ]);
        snippets
    }

    /// Its lights are cut by the shadow maps the frame publishes.
    pub fn new(
        device: &wgpu::Device,
        settings: NeuralFluidsSettings,
        has_reprojection: bool,
    ) -> Self {
        Self::build(device, settings, has_reprojection, None)
    }

    /// Its lights are cut by rays against the frame's meshes, for a graph that
    /// draws no shadow maps (`helio_light_api::shadows_traced`). The device has
    /// ray queries.
    pub fn traced(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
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
            settings,
            has_reprojection,
            Some(Box::new(occluders)),
        )
    }

    /// Lights the volumes by the frame's volume `air_light` too
    /// (`helio_frame_api::air_light::request`; none: by the lights alone).
    pub fn with_air_light(mut self, air_light: Option<&'static str>) -> Self {
        self.air_light = air_light;
        self
    }

    fn build(
        device: &wgpu::Device,
        settings: NeuralFluidsSettings,
        has_reprojection: bool,
        occluders: Option<Box<RayOccluders>>,
    ) -> Self {
        use wgpu::BufferBindingType::{Storage, Uniform};
        let compute = wgpu::ShaderStages::COMPUTE;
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
            entry(
                16,
                compute,
                texture_ty(float(true), wgpu::TextureViewDimension::D3),
            ),
            entry(17, compute, uniform),
            entry(18, compute, texture_ty(float(false), d2)),
            entry(19, compute, uniform),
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
                texture_binding_view_dimension: None,
            })
            .create_view(&wgpu::TextureViewDescriptor {
                dimension: Some(wgpu::TextureViewDimension::D2Array),
                ..Default::default()
            });
        Self {
            settings,
            has_reprojection,
            resolve_pipeline,
            march_pipeline,
            march_layout,
            temporal_pipeline,
            temporal_layout,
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
            sun: None,
            no_sun: sun_transmittance::stand_in(device),
            air_light: None,
            no_air_light: air_light::stand_in(device),
            cache: GpuCache::new(),
            targets: None,
            quiet: true,
            write_idx: 0,
            history_valid: false,
            last_frame: None,
            frame: 0,
        }
    }

    /// Dims the sun by what the frame's other media take from it
    /// (`sun_transmittance::current`; none: nothing does).
    pub fn with_sun_transmittance(mut self, sun: Option<SunTransmittance>) -> Self {
        self.sun = sun;
        self
    }

    /// Whether the pass drew nothing (nothing holds fluid).
    pub fn is_quiet(&self) -> bool {
        self.quiet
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
                    texture_binding_view_dimension: None,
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
}

impl RenderPass for NeuralFluidsPass {
    fn name(&self) -> &'static str {
        "NeuralFluids"
    }

    fn scene_buffers(&self) -> &'static [&'static str] {
        const SCENE_BUFFERS: &[&str] = &[helio_light_api::LIGHT_LIST, NEURAL_FLUIDS_VOLUMES];
        if self.occluders.is_none() {
            return SCENE_BUFFERS;
        }
        helio_frame_api::static_names(&[SCENE_BUFFERS, &RayOccluders::SCENE_BUFFERS].concat())
    }

    fn reads(&self) -> &'static [&'static str] {
        let mut reads = vec![gbuffer::DEPTH];
        reads.extend(DENSITY_KEYS);
        reads.extend(self.sun.iter().flat_map(|sun| [sun.map, sun.frame]));
        if self.occluders.is_none() {
            reads.extend([
                helio_light_api::SHADOW_ATLAS,
                helio_light_api::STATIC_SHADOW_ATLAS,
                helio_light_api::SHADOW_MATRICES,
            ]);
        }
        reads.extend(self.air_light);
        helio_frame_api::static_names(&reads)
    }

    fn writes(&self) -> &'static [&'static str] {
        &[NEURAL_FLUIDS_LAYER, NEURAL_FLUIDS_LAYER_INFO]
    }

    fn declare_frame_demands(
        &mut self,
        _ctx: &PrepareContext,
        demands: &mut helio_core::FrameDemands,
    ) {
        // Only asked of a member: a volume row is live.
        if self.occluders.is_none() {
            demands.demand(helio_light_api::SUN_SHADOW_MAPS);
        }
    }

    fn declare_resources(&self, builder: &mut ResourceBuilder) {
        if self.occluders.is_some() {
            RayOccluders::declare(builder);
        }
        if self.has_reprojection {
            builder.read(history::REPROJECTION);
        }
        if let Some(air_light) = self.air_light {
            builder.read_optional(air_light);
        }
        let sun = self.sun.iter().flat_map(|sun| [sun.map, sun.frame]);
        for key in DENSITY_KEYS.into_iter().chain(sun) {
            builder.read_optional(key);
        }
    }

    fn is_member(&mut self, scene: &mut SceneContent<'_>) -> bool {
        scene.holds_rows(NEURAL_FLUIDS_VOLUMES)
    }

    fn on_leave(&mut self, _device: &wgpu::Device) {
        self.quiet = true;
        self.history_valid = false;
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
        let Some(targets) = self.targets.as_ref().filter(|_| !self.quiet) else {
            return;
        };
        for (name, layer) in [
            (NEURAL_FLUIDS_LAYER, &targets.history[self.write_idx]),
            (NEURAL_FLUIDS_LAYER_INFO, &targets.info),
        ] {
            // SAFETY: the pass owns its targets and outlives the frame's
            // registry, as every pass-owned publication.
            let view =
                unsafe { std::mem::transmute::<&wgpu::TextureView, &'a wgpu::TextureView>(layer) };
            frame.write_texture_view(ResourceKey::new(name), view, "NeuralFluids");
        }
    }

    fn on_resize(&mut self, _device: &wgpu::Device, _size: helio_core::RenderSize) {
        self.history_valid = false;
    }

    fn execute(&mut self, ctx: &mut PassContext) -> HelioResult<()> {
        let registry = ctx.registry;
        let density = (
            registry.buffer_binding(DENSITY_FRAME),
            registry.texture_binding(DENSITY_SHAPES),
            registry.texture_binding(DENSITY_BANDS),
        );
        let (Some(density_frame), Some(atlas), Some(sim_density)) = density else {
            self.quiet = true;
            return Ok(());
        };
        self.quiet = false;
        let device = ctx.device;
        let size = ctx.depth.texture().size();
        self.ensure_targets(device, [size.width, size.height]);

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
                low_size: low,
                full_size: full,
                frame: self.frame,
                steps: self.settings.steps,
                ms_interval: self.settings.ms_interval,
                local_lights: u32::from(self.settings.local_lights),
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
        let air = self
            .air_light
            .and_then(|volume| registry.texture_binding(volume))
            .unwrap_or(&self.no_air_light);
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
        let (sun_map, sun_frame) = self
            .sun
            .and_then(|sun| {
                registry
                    .texture_binding(sun.map)
                    .zip(registry.buffer_binding(sun.frame))
            })
            .unwrap_or((&self.no_sun.0, &self.no_sun.1));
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
            bind(15, view(sim_density)),
            bind(16, view(air)),
            bind(17, density_frame.as_entire_binding()),
            bind(18, view(sun_map)),
            bind(19, sun_frame.as_entire_binding()),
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
        drop(cmds);
        self.write_idx = write_idx;
        self.history_valid = true;
        Ok(())
    }
}
