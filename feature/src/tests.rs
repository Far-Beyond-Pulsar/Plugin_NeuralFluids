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
    assert_eq!(std::mem::size_of::<NeuralFluidsVolumeRow>(), 28 * 4);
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
        assert!(crate::MARCH_SHADER.contains(&line), "missing `{line}`");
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
    validates(crate::MARCH_SHADER, &crate::NeuralFluidsPass::march_snippets());
    validates(
        include_str!("../shaders/neural_fluids_temporal.wgsl"),
        &[helio_frame_api::history::SNIPPET],
    );
    validates(include_str!("../shaders/neural_fluids_composite.wgsl"), &[]);
}

#[test]
fn the_obstacle_placement_validates() {
    let source = helio_scene_join::placement_source(Some(&crate::scene_rows::OBSTACLE_PLACEMENT));
    validates(&source, &[]);
}

#[test]
fn the_sim_shader_validates() {
    validates(
        include_str!("../shaders/neural_fluids_sim.wgsl"),
        &[crate::VOLUME_ROW_SNIPPET],
    );
}

#[test]
fn the_liquid_shader_validates() {
    validates(crate::LIQUID_SHADER, &[crate::VOLUME_ROW_SNIPPET]);
}

#[test]
fn the_liquid_constants_match_the_crate() {
    for (name, value) in [
        ("MAX_NEIGHBOURS", crate::MAX_NEIGHBOURS),
        ("PBF_ITERATIONS", crate::PBF_ITERATIONS),
        ("MAX_SPLAT_RADIUS", crate::MAX_SPLAT_RADIUS),
        ("MAX_SIM_VOLUMES", crate::MAX_SIM_VOLUMES),
        ("MAX_OBSTACLES", crate::MAX_OBSTACLES),
    ] {
        let line = format!("const {name}: u32 = {value}u;");
        assert!(crate::LIQUID_SHADER.contains(&line), "missing `{line}`");
    }
    let grid = format!("const MAX_GRID_SIDE: i32 = {};", crate::MAX_GRID_SIDE);
    assert!(crate::LIQUID_SHADER.contains(&grid), "missing `{grid}`");
    assert!(crate::LIQUID_SHADER.contains(&format!(
        "const LIQUID_SHAPE_KEY: u32 = {:#x}u;",
        crate::LIQUID_SHAPE_KEY
    )));
    // The advection simulation and the march both skip or read the liquid
    // marker, so both declare it.
    let key = format!(
        "const LIQUID_SHAPE_KEY: u32 = {:#x}u;",
        crate::LIQUID_SHAPE_KEY
    );
    for source in [
        include_str!("../shaders/neural_fluids_sim.wgsl"),
        crate::MARCH_SHADER,
    ] {
        assert!(source.contains(&key), "missing `{key}`");
    }
}

#[test]
fn sim_constants_match_the_crate_in_both_shaders() {
    for source in [
        crate::MARCH_SHADER,
        include_str!("../shaders/neural_fluids_sim.wgsl"),
    ] {
        assert!(source.contains(&format!(
            "const MAX_SIM_VOLUMES: u32 = {}u;",
            crate::MAX_SIM_VOLUMES
        )));
        assert!(source.contains(&format!(
            "const SIMULATED_SHAPE_KEY: u32 = {:#x}u;",
            crate::SIMULATED_SHAPE_KEY
        )));
    }
}

#[test]
fn the_obstacle_row_is_what_the_join_writes() {
    assert_eq!(std::mem::size_of::<crate::NeuralFluidsObstacleRow>(), 20 * 4);
    assert_eq!(
        crate::scene_rows::NEURAL_FOG_OBSTACLE_SOURCE_ROW_BYTES,
        12 * 4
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

/// The liquid solver on a real device: the particles stay in their box,
/// gravity settles them, and the splat deposits mass. Skips without a GPU
/// adapter.
#[test]
fn the_liquid_solver_keeps_its_particles_in_the_box_and_settles() {
    let instance = wgpu::Instance::default();
    let Ok(adapter) = pollster::block_on(instance.request_adapter(&Default::default())) else {
        eprintln!("no GPU adapter: skipped");
        return;
    };
    let (device, queue) = pollster::block_on(adapter.request_device(&Default::default())).unwrap();
    use wgpu::BufferUsages as U;
    let buffer = |size: u64, usage| {
        device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size,
            usage,
            mapped_at_creation: false,
        })
    };
    // One liquid row: a 2 m box (half extents 1), identity transform.
    let row = NeuralFluidsVolumeRow {
        inv: [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]],
        enabled: 1,
        shape_key: crate::LIQUID_SHAPE_KEY,
        density: 1.0,
        anisotropy: 0.2,
        albedo: [1.0; 4],
        emission: [0.0; 4],
        extent: [1.0, 1.0, 1.0, 1.0],
    };
    let rows = buffer(112, U::STORAGE | U::COPY_DST);
    queue.write_buffer(&rows, 0, bytemuck::bytes_of(&row));
    // One unplaced obstacle row: strength 0, no colliders in this test.
    let obstacles = buffer(80, U::STORAGE | U::COPY_DST);
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: None,
        size: wgpu::Extent3d {
            width: 32,
            height: 32,
            depth_or_array_layers: 32,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D3,
        format: wgpu::TextureFormat::Rgba16Float,
        usage: wgpu::TextureUsages::STORAGE_BINDING,
        view_formats: &[],
    });
    let view = tex.create_view(&Default::default());
    let count = 4096u32;
    let mut slot = None;
    crate::liquid::ensure(
        &mut slot,
        &device,
        32,
        1,
        &[0],
        count,
        0.35,
        &rows,
        &obstacles,
        [view.clone(), view.clone()],
    );
    // One step spawns; read the settled-start centre of mass, then step on.
    crate::liquid::step(&mut slot, &device, &queue, 1.0 / 60.0, 0.1, 0.35, 1.0, 0, 32, 1);
    let read = |buf: &wgpu::Buffer, len: u64| -> Vec<u8> {
        let staging = buffer(len, U::MAP_READ | U::COPY_DST);
        let mut cmds = device.create_command_encoder(&Default::default());
        cmds.copy_buffer_to_buffer(buf, 0, &staging, 0, len);
        queue.submit([cmds.finish()]);
        staging
            .slice(..)
            .map_async(wgpu::MapMode::Read, |r| r.unwrap());
        device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        staging.slice(..).get_mapped_range().expect("mapped").to_vec()
    };
    let com_start = {
        let l = slot.as_ref().unwrap();
        let (bands, _) = l.parts();
        let data = read(&bands[0].pos_a, count as u64 * 16);
        let xs: &[[f32; 4]] = bytemuck::cast_slice(&data);
        xs.iter().map(|p| p[1]).sum::<f32>() / xs.len() as f32
    };
    for _ in 1..120 {
        crate::liquid::step(&mut slot, &device, &queue, 1.0 / 60.0, 0.1, 0.35, 1.0, 0, 32, 1);
    }
    let mass = {
        let l = slot.as_ref().unwrap();
        let (bands, splat) = l.parts();
        let data = read(&bands[0].pos_a, count as u64 * 16);
        let xs: &[[f32; 4]] = bytemuck::cast_slice(&data);
        for p in xs {
            for k in 0..3 {
                assert!(p[k].is_finite(), "{p:?}");
                assert!(p[k] >= -0.02 && p[k] <= 2.02, "particle left the box: {p:?}");
            }
        }
        let com_end = xs.iter().map(|p| p[1]).sum::<f32>() / xs.len() as f32;
        assert!(
            com_end < com_start - 0.2,
            "gravity did not settle the liquid: {com_start} -> {com_end}"
        );
        let splat_data = read(splat, 32 * 32 * 32 * 4);
        let voxels: &[i32] = bytemuck::cast_slice(&splat_data);
        let mass: f32 = voxels.iter().map(|&v| v as f32).sum::<f32>() / 4096.0;
        assert!(mass.is_finite() && mass > 0.0, "the splat deposited nothing");
        mass
    };
    assert!(mass > 0.0);
}
