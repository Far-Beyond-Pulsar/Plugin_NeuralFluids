//! The volumes on the frame's ray streams (`helio_frame_api::rays::stream`):
//! one medium's tracer, for a consumer whose rays cross media (the reference
//! path tracer). It reads the rows and the density the march reads
//! (`neural_fluids_density.wgsl`), and nothing of how the march lights them:
//! what the march's network and probes are checked against.

use std::sync::Arc;

use helio_core::gpu_cache::GpuCache;
use helio_core::shader::DeferredCompute;
use helio_core::{PassContext, RenderPass, Result as HelioResult};
use helio_frame_api::rays::stream::{self, RayClass, Stream, Tracer, TracerId};
use pulsar_scenedb::gpu::BufferKey;
use wgpu::util::DeviceExt;

use crate::pass::{bind, view};
use crate::{
    NeuralFluidsSettings, DENSITY_BANDS, DENSITY_FRAME, DENSITY_KEYS, DENSITY_SHAPES,
    NEURAL_FLUIDS_VOLUMES,
};

/// The snippets of the tracer's shader.
pub(crate) const RAYS_SNIPPETS: [helio_core::shader::ShaderSnippet; 8] = [
    helio_frame_api::sampling::HASH_SNIPPET,
    stream::SNIPPET,
    helio_frame_api::gbuffer::SURFACE_SNIPPET,
    stream::SURFACE_SNIPPET,
    stream::MEDIUM_SNIPPET,
    stream::MEDIUM_TRACK_SNIPPET,
    crate::VOLUME_ROW_SNIPPET,
    crate::DENSITY_SNIPPET,
];

/// The volumes' tracer, for `RegisterRayTracer::medium_tracer`.
pub fn tracer() -> Tracer {
    Tracer {
        name: "neural_fluids",
        supported: Arc::new(|env| {
            env.setting::<NeuralFluidsSettings>()
                .copied()
                .unwrap_or_default()
                .enabled
        }),
        trace: Arc::new(|build, stream, id| {
            let pass = NeuralFluidsRaysPass::new(build.env.device, stream, id);
            build.graph.add_pass(Box::new(pass));
            Ok(())
        }),
        // The trace writes a meeting's row as it takes the ray.
        surface: Arc::new(|_, _, _| Ok(())),
    }
}

/// One stream's rays through the volumes.
pub struct NeuralFluidsRaysPass {
    stream: Stream,
    trace: DeferredCompute,
    tracer: wgpu::Buffer,
    sampler: wgpu::Sampler,
    cache: GpuCache,
    reads: &'static [&'static str],
    writes: &'static [&'static str],
}

impl NeuralFluidsRaysPass {
    pub fn new(device: &wgpu::Device, stream: &Stream, id: TracerId) -> Self {
        let module = helio_core::shader::module_with(
            device,
            "Neural Fluids Rays",
            helio_core::include_wgsl!("../shaders/neural_fluids_rays.wgsl"),
            &RAYS_SNIPPETS,
        );
        let mut writes = vec![stream.hits];
        writes.extend(stream.surfaces);
        let mut reads = vec![stream.header, stream.rays];
        reads.extend(&writes);
        Self {
            trace: helio_core::shader::create_compute_pipeline_deferred(
                device,
                wgpu::ComputePipelineDescriptor {
                    label: Some("Neural Fluids Rays"),
                    layout: None,
                    module: &module,
                    entry_point: Some(match stream.class {
                        RayClass::Nearest => "trace_nearest",
                        RayClass::Occlusion => "trace_occlusion",
                    }),
                    compilation_options: Default::default(),
                    cache: None,
                },
            ),
            tracer: device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("Neural Fluids Rays"),
                contents: bytemuck::bytes_of(&[id.0, 0, 0, 0]),
                usage: wgpu::BufferUsages::UNIFORM,
            }),
            sampler: device.create_sampler(&wgpu::SamplerDescriptor {
                label: Some("Neural Fluids Rays"),
                mag_filter: wgpu::FilterMode::Linear,
                min_filter: wgpu::FilterMode::Linear,
                ..Default::default()
            }),
            cache: GpuCache::new(),
            reads: helio_frame_api::static_names(&reads),
            writes: helio_frame_api::static_names(&writes),
            stream: stream.clone(),
        }
    }
}

impl RenderPass for NeuralFluidsRaysPass {
    fn name(&self) -> &'static str {
        "NeuralFluidsRays"
    }

    fn scene_buffers(&self) -> &'static [&'static str] {
        &[NEURAL_FLUIDS_VOLUMES]
    }

    fn reads(&self) -> &'static [&'static str] {
        self.reads
    }

    fn writes(&self) -> &'static [&'static str] {
        self.writes
    }

    fn declare_resources(&self, builder: &mut helio_core::graph::ResourceBuilder) {
        // Published while a live volume has a density.
        for key in DENSITY_KEYS {
            builder.read_optional(key);
        }
    }

    fn execute(&mut self, ctx: &mut PassContext) -> HelioResult<()> {
        self.cache.end_frame();
        let registry = ctx.registry;
        let (Some(rows), Some(frame), Some(shapes), Some(bands)) = (
            ctx.scene_buffers.get(BufferKey::of(NEURAL_FLUIDS_VOLUMES)),
            registry.buffer_binding(DENSITY_FRAME),
            registry.texture_binding(DENSITY_SHAPES),
            registry.texture_binding(DENSITY_BANDS),
        ) else {
            return Ok(());
        };
        let (Some(header), Some(rays), Some(hits)) = (
            registry.buffer_binding(self.stream.header),
            registry.buffer_binding(self.stream.rays),
            registry.buffer_binding(self.stream.hits),
        ) else {
            return Ok(());
        };
        let mut entries = vec![
            bind(0, header.as_entire_binding()),
            bind(1, rays.as_entire_binding()),
            bind(2, hits.as_entire_binding()),
            bind(4, rows.buffer.as_entire_binding()),
            bind(5, frame.as_entire_binding()),
            bind(6, view(shapes)),
            bind(7, view(bands)),
            bind(8, wgpu::BindingResource::Sampler(&self.sampler)),
            bind(9, self.tracer.as_entire_binding()),
        ];
        if let Some(surfaces) = self.stream.surfaces {
            let Some(surfaces) = registry.buffer_binding(surfaces) else {
                return Ok(());
            };
            entries.push(bind(3, surfaces.as_entire_binding()));
        }
        let group = self.cache.bind_group(
            ctx.device,
            &wgpu::BindGroupDescriptor {
                label: Some("Neural Fluids Rays"),
                layout: &self.trace.get_bind_group_layout(0),
                entries: &entries,
            },
        );
        let header = header.clone();
        let mut cmds = ctx.graphics_cmds();
        let mut pass = cmds.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("NeuralFluidsRays"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&self.trace);
        pass.set_bind_group(0, Some(&group), &[]);
        pass.dispatch_workgroups_indirect(&header, 0);
        Ok(())
    }
}
