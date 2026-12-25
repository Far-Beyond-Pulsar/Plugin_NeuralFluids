use crate::presets::{generate_volume, VolumeKind};
use crate::shapes::{Shape, ShapeSource, SHAPE_MIPS};
use crate::weights::{MlpWeights, MLP_INPUTS};
use crate::{NeuralFluidsSettings, NeuralFluidsVolumeRow};

fn validates(source: &str, snippets: &[helio_core::shader::ShaderSnippet]) {
    let resolved = helio_core::shader::resolve_with(source, snippets);
    let module = naga::front::wgsl::parse_str(&resolved)
        .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&resolved)));
    naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::all(),
    )
    .validate(&module)
    .expect("valid");
}

#[test]
fn row_sizes_match_the_shader_and_the_join() {
    assert_eq!(std::mem::size_of::<NeuralFluidsVolumeRow>(), 44 * 4);
    let row = include_str!("../shaders/neural_fluids_volume_row.wgsl");
    // Six vec4s before the sim block (the matrix's three, albedo, emission,
    // extent), then the sim block's four.
    assert_eq!(row.matches("vec4<f32>").count(), 10);
    assert_eq!(std::mem::size_of::<crate::NeuralFluidsSimRow>(), 16 * 4);
    assert_eq!(
        crate::scene_rows::VOLUME_SOURCE_ROW_BYTES,
        16 + std::mem::size_of::<NeuralFluidsVolumeRow>() as u64
    );
}

#[test]
fn shader_bounds_match_the_crate() {
    for (name, value) in [
        ("MAX_VOLUMES", crate::MAX_VOLUMES),
        ("MAX_PIXEL_VOLUMES", crate::MAX_PIXEL_VOLUMES),
        ("MAX_VOLUME_LIGHTS", crate::MAX_VOLUME_LIGHTS),
        ("MAX_SHAPES", crate::MAX_SHAPES),
        ("MAX_STEPS", crate::MAX_STEPS),
        ("MAX_LIGHT_SCAN", crate::MAX_LIGHT_SCAN),
    ] {
        let line = format!("const {name}: u32 = {value}u;");
        assert!(
            crate::MARCH_SHADER.contains(&line) || crate::DENSITY_SNIPPET.source.contains(&line),
            "missing `{line}`"
        );
    }
}

#[test]
fn shipped_weights_load_and_give_non_negative_outputs() {
    let weights = MlpWeights::from_bytes(include_bytes!("../assets/weights.bin")).unwrap();
    let out = weights.eval_cpu(&[0.5; MLP_INPUTS]);
    assert!(out.iter().all(|v| v.is_finite() && *v >= 0.0), "{out:?}");
}

#[test]
fn presets_are_deterministic_and_fill_their_box() {
    for kind in VolumeKind::ALL {
        let a = generate_volume(kind, 7, 32);
        assert_eq!(a.data, generate_volume(kind, 7, 32).data, "{kind:?}");
        assert_eq!(a.data.iter().copied().max(), Some(255), "{kind:?}");
    }
}

#[test]
fn a_shape_is_resampled_to_the_atlas_slot_with_its_mips() {
    let mut volume = generate_volume(VolumeKind::Clouds, 1, 16);
    volume.data.fill(200);
    let shape = Shape::from_volume(&volume);
    assert_eq!(shape.mips.len(), SHAPE_MIPS as usize);
    assert_eq!(shape.mips[0].len(), 128 * 128 * 128);
    assert!(shape.mips.iter().all(|m| m.iter().all(|&v| v == 200)));
}

#[test]
fn shape_keys_differ_by_what_they_name_and_are_never_zero() {
    let preset = |kind, seed| ShapeSource::Preset { kind, seed }.key();
    assert_ne!(preset(VolumeKind::Smoke, 1), preset(VolumeKind::Smoke, 2));
    assert_ne!(preset(VolumeKind::Smoke, 1), preset(VolumeKind::Clouds, 1));
    assert_ne!(preset(VolumeKind::Plume, 0), 0);
}

#[test]
fn settings_default_to_half_resolution() {
    let settings = NeuralFluidsSettings::default();
    assert_eq!(
        (settings.enabled, settings.divisor, settings.steps),
        (true, 2, 64)
    );
}

#[test]
fn the_shaders_validate() {
    validates(
        crate::MARCH_SHADER,
        &crate::NeuralFluidsPass::march_snippets(),
    );
    use helio_mats::MaterialBindingMode::{BindingArray, Expanded};
    for mode in [BindingArray, Expanded] {
        let table = helio_mats::MaterialBindingConfig {
            mode,
            max_textures: 11,
        };
        validates(
            &crate::pass::traced_march_source(table),
            &crate::NeuralFluidsPass::traced_march_snippets(),
        );
    }
    validates(
        include_str!("../shaders/neural_fluids_temporal.wgsl"),
        &[helio_frame_api::history::SNIPPET],
    );
}

#[test]
fn the_shadow_shader_validates() {
    validates(
        include_str!("../shaders/neural_fluids_shadow.wgsl"),
        &crate::density::SHADOW_SNIPPETS,
    );
}

#[test]
fn the_rays_shader_validates_and_bounds_a_simulated_density() {
    let source = include_str!("../shaders/neural_fluids_rays.wgsl");
    validates(source, &crate::rays::RAYS_SNIPPETS);
    let bound = format!("const SIM_DENSEST: f32 = {:.1};", crate::sim::GAS_MAX);
    assert!(source.contains(&bound), "missing `{bound}`");
}

#[test]
fn the_band_shader_validates() {
    validates(include_str!("../shaders/neural_fluids_band.wgsl"), &[]);
}

#[test]
fn the_collider_gather_validates_and_its_records_are_the_solvers() {
    validates(
        include_str!("../shaders/neural_fluids_colliders.wgsl"),
        &crate::sim::gather_snippets(),
    );
    // The gather writes nf_solver's record (its snippet, not a copy): 8 vec4.
    assert_eq!(std::mem::size_of::<nf_solver::ColliderRecord>(), 8 * 16);
    assert_eq!(
        nf_solver::kernels::COLLIDER_WGSL
            .matches(": vec4<f32>,")
            .count(),
        8
    );
    assert!(!include_str!("../shaders/neural_fluids_colliders.wgsl").contains("struct Coll "));
}

#[test]
fn sim_constants_match_the_shaders() {
    for line in [
        format!("const MAX_SIM_VOLUMES: u32 = {}u;", crate::MAX_SIM_VOLUMES),
        format!(
            "const SIMULATED_SHAPE_KEY: u32 = {:#x}u;",
            crate::SIMULATED_SHAPE_KEY
        ),
        format!(
            "const LIQUID_SHAPE_KEY: u32 = {:#x}u;",
            crate::LIQUID_SHAPE_KEY
        ),
    ] {
        assert!(
            crate::DENSITY_SNIPPET.source.contains(&line),
            "missing `{line}`"
        );
    }
}

#[test]
fn the_band_params_match_the_shader() {
    // dims vec4, side, mode, scale, max_value: 32 bytes.
    let source = include_str!("../shaders/neural_fluids_band.wgsl");
    for field in [
        "dims: vec4<u32>",
        "side: u32",
        "mode: u32",
        "scale: f32",
        "max_value: f32",
    ] {
        assert!(source.contains(field), "missing `{field}`");
    }
}

#[test]
fn the_obstacle_rows_are_the_frames_placed_colliders() {
    assert_eq!(
        crate::NEURAL_FLUIDS_OBSTACLE_ROWS.name(),
        crate::NEURAL_FLUIDS_OBSTACLES
    );
    assert_eq!(
        helio_core::BufferContract::<helio_frame_api::collision::PlacedCollider>::ROW_BYTES,
        u64::from(helio_frame_api::collision::PLACED_WORDS) * 4
    );
}

/// The shader's network gives what the CPU evaluation (the trainer's
/// reference) gives. Skips without a GPU adapter.
#[test]
fn the_shader_network_matches_the_cpu() {
    let instance = wgpu::Instance::default();
    let Ok(adapter) = pollster::block_on(instance.request_adapter(&Default::default())) else {
        eprintln!("no GPU adapter: skipped");
        return;
    };
    let (device, queue) = pollster::block_on(adapter.request_device(&Default::default())).unwrap();
    let weights = MlpWeights::from_bytes(include_bytes!("../assets/weights.bin")).unwrap();

    const COUNT: usize = 64;
    let inputs: Vec<[f32; MLP_INPUTS]> = (0..COUNT)
        .map(|i| std::array::from_fn(|k| ((i * 7 + k * 13) % 29) as f32 / 29.0))
        .collect();
    let source = format!(
        "{}\n{}",
        crate::MLP_SHADER,
        "@group(0) @binding(0) var<uniform> mlp: MlpWeights;
         @group(0) @binding(1) var<storage, read> inputs: array<array<f32, 12>>;
         @group(0) @binding(2) var<storage, read_write> outputs: array<vec2<f32>>;
         @compute @workgroup_size(64)
         fn main(@builtin(global_invocation_id) id: vec3<u32>) {
             outputs[id.x] = mlp_eval(inputs[id.x]);
         }"
    );
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: None,
        source: wgpu::ShaderSource::Wgsl(source.into()),
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: None,
        layout: None,
        module: &module,
        entry_point: Some("main"),
        compilation_options: Default::default(),
        cache: None,
    });
    let buffer = |size: u64, usage| {
        device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size,
            usage,
            mapped_at_creation: false,
        })
    };
    use wgpu::BufferUsages as U;
    let uniform = buffer(
        std::mem::size_of::<MlpWeights>() as u64,
        U::UNIFORM | U::COPY_DST,
    );
    queue.write_buffer(&uniform, 0, bytemuck::bytes_of(&weights));
    let input = buffer((COUNT * MLP_INPUTS * 4) as u64, U::STORAGE | U::COPY_DST);
    queue.write_buffer(&input, 0, bytemuck::cast_slice(&inputs));
    let output = buffer((COUNT * 8) as u64, U::STORAGE | U::COPY_SRC);
    let read = buffer((COUNT * 8) as u64, U::MAP_READ | U::COPY_DST);
    let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &pipeline.get_bind_group_layout(0),
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: uniform.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: input.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: output.as_entire_binding(),
            },
        ],
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    {
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &group, &[]);
        pass.dispatch_workgroups(1, 1, 1);
    }
    encoder.copy_buffer_to_buffer(&output, 0, &read, 0, (COUNT * 8) as u64);
    queue.submit([encoder.finish()]);
    read.slice(..)
        .map_async(wgpu::MapMode::Read, |r| r.unwrap());
    device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    let data = read.slice(..).get_mapped_range().unwrap();
    let got: &[[f32; 2]] = bytemuck::cast_slice(&data);
    for (input, got) in inputs.iter().zip(got) {
        let want = weights.eval_cpu(input);
        for k in 0..2 {
            assert!(
                (got[k] - want[k]).abs() <= 1e-4 + want[k] * 1e-3,
                "{got:?} {want:?}"
            );
        }
    }
}

/// A view that stands still keeps last frame's pixels exactly, whatever the
/// two frames' jitters are: none of its history is resampled.
#[test]
fn a_still_view_reads_its_history_unblurred() {
    use wgpu::util::DeviceExt;
    let instance = wgpu::Instance::default();
    let Ok(adapter) = pollster::block_on(instance.request_adapter(&Default::default())) else {
        eprintln!("no GPU adapter: skipped");
        return;
    };
    let (device, queue) = pollster::block_on(adapter.request_device(&Default::default())).unwrap();
    const SIZE: u32 = 32;
    let source = helio_core::shader::resolve_with(
        include_str!("../shaders/neural_fluids_temporal.wgsl"),
        &[helio_frame_api::history::SNIPPET],
    );
    // In a format this test can read back.
    let source = source.replace("rgba16float, write", "rgba32float, write");
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: None,
        source: wgpu::ShaderSource::Wgsl(source.into()),
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: None,
        layout: None,
        module: &module,
        entry_point: Some("cs_temporal"),
        compilation_options: Default::default(),
        cache: None,
    });

    let projection = glam::Mat4::perspective_infinite_reverse_rh(1.0, 1.0, 0.1);
    let jittered = |jitter: [f32; 2]| {
        glam::Mat4::from_translation(glam::vec3(jitter[0], jitter[1], 0.0)) * projection
    };
    let pixels = |x: f32, y: f32| [x * 2.0 / SIZE as f32, y * 2.0 / SIZE as f32];
    let (previous, this) = (pixels(-0.4, 0.3), pixels(0.45, -0.35));
    let mut camera = <helio_core::GpuCameraUniforms as bytemuck::Zeroable>::zeroed();
    camera.view_proj = jittered(this).to_cols_array();
    camera.inv_view_proj = jittered(this).inverse().to_cols_array();
    camera.jitter_frame = [this[0], this[1], 1.0, 0.0];
    let reprojection = helio_frame_api::history::HistoryReprojection::new(
        camera.view_proj,
        [0.0; 3],
        jittered(previous).to_cols_array(),
        glam::Mat4::IDENTITY.to_cols_array(),
    )
    .with_jitter(previous, this)
    .with_previous(true, 1);

    let buffer = |contents: &[u8], usage| {
        device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None,
            contents,
            usage,
        })
    };
    use wgpu::BufferUsages as U;
    let cameras = buffer(bytemuck::cast_slice(&[camera, camera]), U::STORAGE);
    // Only history: the current frame's weight is 0.
    let params = buffer(bytemuck::cast_slice(&[0, 1, SIZE, SIZE]), U::UNIFORM);
    let reprojection = buffer(bytemuck::bytes_of(&reprojection), U::UNIFORM);
    let texture = |format, texels: &[u8]| {
        device
            .create_texture_with_data(
                &queue,
                &wgpu::TextureDescriptor {
                    label: None,
                    size: wgpu::Extent3d {
                        width: SIZE,
                        height: SIZE,
                        depth_or_array_layers: 1,
                    },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format,
                    usage: wgpu::TextureUsages::TEXTURE_BINDING,
                    view_formats: &[],
                    texture_binding_view_dimension: None,
                },
                Default::default(),
                texels,
            )
            .create_view(&Default::default())
    };
    let grid = || (0..SIZE).flat_map(|y| (0..SIZE).map(move |x| (x, y)));
    // Every neighbourhood of the current frame spans 0 to 1, so the history
    // is never clipped to it.
    let current: Vec<[f32; 4]> = grid().map(|(x, y)| [((x + y) % 2) as f32; 4]).collect();
    let info = vec![[7.0f32, 0.0, 0.0, 0.0]; (SIZE * SIZE) as usize];
    let held: Vec<u8> = grid()
        .flat_map(|(x, y)| [((x * 97 + y * 61) % 256) as u8; 4])
        .collect();
    let current = texture(
        wgpu::TextureFormat::Rgba32Float,
        bytemuck::cast_slice(&current),
    );
    let info = texture(
        wgpu::TextureFormat::Rgba32Float,
        bytemuck::cast_slice(&info),
    );
    let history = texture(wgpu::TextureFormat::Rgba8Unorm, &held);
    let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
        mag_filter: wgpu::FilterMode::Linear,
        min_filter: wgpu::FilterMode::Linear,
        ..Default::default()
    });
    let out = device.create_texture(&wgpu::TextureDescriptor {
        label: None,
        size: wgpu::Extent3d {
            width: SIZE,
            height: SIZE,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba32Float,
        usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    let out_view = out.create_view(&Default::default());
    let entries = [
        cameras.as_entire_binding(),
        params.as_entire_binding(),
        reprojection.as_entire_binding(),
        wgpu::BindingResource::TextureView(&current),
        wgpu::BindingResource::TextureView(&info),
        wgpu::BindingResource::TextureView(&history),
        wgpu::BindingResource::Sampler(&sampler),
        wgpu::BindingResource::TextureView(&out_view),
    ];
    let entries: Vec<_> = (0..)
        .zip(entries)
        .map(|(binding, resource)| wgpu::BindGroupEntry { binding, resource })
        .collect();
    let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &pipeline.get_bind_group_layout(0),
        entries: &entries,
    });
    let row = SIZE * 16;
    let read = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: u64::from(row * SIZE),
        usage: U::MAP_READ | U::COPY_DST,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    {
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &group, &[]);
        pass.dispatch_workgroups(SIZE.div_ceil(8), SIZE.div_ceil(8), 1);
    }
    encoder.copy_texture_to_buffer(
        out.as_image_copy(),
        wgpu::TexelCopyBufferInfo {
            buffer: &read,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(row),
                rows_per_image: None,
            },
        },
        out.size(),
    );
    queue.submit([encoder.finish()]);
    read.slice(..)
        .map_async(wgpu::MapMode::Read, |r| r.unwrap());
    device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    let data = read.slice(..).get_mapped_range().unwrap();
    let got: &[[f32; 4]] = bytemuck::cast_slice(&data);
    for ((at, got), want) in grid().zip(got).zip(held.chunks(4)) {
        let want = f32::from(want[0]) / 255.0;
        assert!(
            (got[0] - want).abs() < 0.01,
            "{at:?}: {} not {want}",
            got[0]
        );
    }
}
