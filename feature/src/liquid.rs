//! The liquid simulation's host side: the particles' buffers, the solver's
//! pipelines and the per-frame dispatches.
//!
//! The shader (`shaders/neural_fluids_liquid.wgsl`) reads the box from the
//! volume row and spawns its own particles, so nothing here needs the rows on
//! the CPU: the host owns the buffers and the dispatch order, one band at a
//! time, into the simulation's ping-pong density texture.

use bytemuck::{Pod, Zeroable};

/// The solver's uniforms, as the shader reads them.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct LiquidParams {
    /// Voxels along one side of a density band.
    pub side: u32,
    /// The bands stacked along z.
    pub bands: u32,
    /// The band this dispatch solves.
    pub band: u32,
    /// The clamped frame delta in seconds.
    pub dt: f32,
    /// x the interaction radius in metres, z the XSPH viscosity (0..1), w the
    /// splat's density gain per particle.
    pub h_visc: [f32; 4],
    /// Unused by the shader (it derives gravity from the row); kept for the
    /// uniform's shape.
    pub gravity: [f32; 4],
    /// The particle count of this band.
    pub count: u32,
    pub _pad: [u32; 7],
}

const _: () = assert!(std::mem::size_of::<LiquidParams>() == 80);

/// One liquid volume's particles: its buffers, the two bind groups the
/// upload's ping-pong parity needs, and whether it has spawned (and at what
/// budget and radius — a change respawns it).
///
/// The buffers are held, not read: they must outlive every dispatch (the bind
/// groups reference them too, but holding them here makes that explicit).
#[allow(dead_code)]
pub(crate) struct Band {
    pub(crate) pos_a: wgpu::Buffer,
    pub(crate) pos_b: wgpu::Buffer,
    pub(crate) vel: wgpu::Buffer,
    pub(crate) rest: wgpu::Buffer,
    pub(crate) uniform: wgpu::Buffer,
    pub(crate) groups: [wgpu::BindGroup; 2],
    pub(crate) spawned: bool,
    pub(crate) signature: (u32, f32),
}

/// The solver's state: every band's particles plus the shared grid and splat
/// buffers (dispatches run one band at a time, so the grid is reused).
///
/// The buffers are held, not read: they must outlive every dispatch (the bind
/// groups reference them too, but holding them here makes that explicit).
#[allow(dead_code)]
pub struct Liquid {
    pipelines: Vec<wgpu::ComputePipeline>,
    bands: Vec<Band>,
    grid: wgpu::Buffer,
    splat: wgpu::Buffer,
    side: u32,
    count: u32,
    liquid_bands: Vec<u32>,
}

impl Liquid {
    /// The bands and the shared splat buffer, for tests and debug views.
    pub(crate) fn parts(&self) -> (&[Band], &wgpu::Buffer) {
        (&self.bands, &self.splat)
    }
}

/// The entry points in dispatch order: spawn and rest once, then the step.
const ENTRY_POINTS: [&str; 10] = [
    "cs_liquid_spawn",
    "cs_liquid_rest",
    "cs_liquid_clear_grid",
    "cs_liquid_predict",
    "cs_liquid_build",
    "cs_liquid_solve",
    "cs_liquid_finalise",
    "cs_liquid_clear",
    "cs_liquid_splat",
    "cs_liquid_upload",
];

/// Makes or remakes the solver's state when the bands, the side or the
/// particle budget change; a band whose budget or radius changed respawns.
#[allow(clippy::too_many_arguments)]
pub fn ensure(
    slot: &mut Option<Liquid>,
    device: &wgpu::Device,
    side: u32,
    bands: u32,
    liquid_bands: &[u32],
    count: u32,
    radius: f32,
    rows: &wgpu::Buffer,
    obstacles: &wgpu::Buffer,
    views: [wgpu::TextureView; 2],
) {
    let rebuild = match slot.as_ref() {
        Some(liquid) => {
            liquid.side != side || liquid.count != count || liquid.liquid_bands != liquid_bands
        }
        None => true,
    };
    if !rebuild {
        // A band whose budget or radius changed respawns in place.
        if let Some(liquid) = slot.as_mut() {
            for (n, _) in liquid_bands.iter().enumerate() {
                if let Some(state) = liquid.bands.get_mut(n) {
                    if state.signature != (count, radius) {
                        state.spawned = false;
                        state.signature = (count, radius);
                    }
                }
            }
        }
        return;
    }
    let module = helio_core::shader::module_with(
        device,
        "Neural Fluids Liquid",
        helio_core::include_wgsl!("../shaders/neural_fluids_liquid.wgsl"),
        &[crate::VOLUME_ROW_SNIPPET],
    );
    // The layout is explicit: an auto-derived one would only carry the
    // bindings each entry point happens to use.
    let uniform = wgpu::BindGroupLayoutEntry {
        binding: 0,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    };
    let ro = |binding: u32| wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only: true },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    };
    let rw = |binding: u32| wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only: false },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    };
    let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("Neural Fluids Liquid BGL"),
        entries: &[
            uniform,
            ro(1),
            ro(2),
            rw(3),
            rw(4),
            rw(5),
            rw(6),
            rw(7),
            wgpu::BindGroupLayoutEntry {
                binding: 8,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::StorageTexture {
                    access: wgpu::StorageTextureAccess::WriteOnly,
                    format: wgpu::TextureFormat::Rgba16Float,
                    view_dimension: wgpu::TextureViewDimension::D3,
                },
                count: None,
            },
            rw(9),
        ],
    });
    let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("Neural Fluids Liquid PL"),
        bind_group_layouts: &[Some(&layout)],
        immediate_size: 0,
    });
    let pipelines: Vec<wgpu::ComputePipeline> = ENTRY_POINTS
        .iter()
        .map(|entry| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("Neural Fluids Liquid"),
                layout: Some(&pipeline_layout),
                module: &module,
                entry_point: Some(*entry),
                compilation_options: Default::default(),
                cache: None,
            })
        })
        .collect();
    // The shared grid and splat: the grid holds the heads then the links
    // (one buffer, so the group stays within the storage-buffer limit),
    // sized for the shader's bound; the splat one voxel per band voxel.
    let cells = crate::MAX_GRID_SIDE as u64;
    let grid = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("Neural Fluids Liquid Grid"),
        size: (cells * cells * cells + count as u64) * 4,
        usage: wgpu::BufferUsages::STORAGE,
        mapped_at_creation: false,
    });
    let splat = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("Neural Fluids Liquid Splat"),
        size: bands as u64 * side as u64 * side as u64 * side as u64 * 4,
        // COPY_SRC: the tests and debug views read the mass back.
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    // The band builders borrow nothing of the new state itself.
    let particle = |label: &str| {
        device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: count as u64 * 16,
            // COPY_SRC: the tests and debug views read the positions back.
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        })
    };
    let group = |state_uniform: &wgpu::Buffer,
                 pos_a: &wgpu::Buffer,
                 pos_b: &wgpu::Buffer,
                 vel: &wgpu::Buffer,
                 rest: &wgpu::Buffer,
                 parity: usize| {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Neural Fluids Liquid"),
            layout: &layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: state_uniform.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: rows.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: obstacles.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: pos_a.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: pos_b.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: vel.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: grid.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: splat.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 8,
                    resource: wgpu::BindingResource::TextureView(&views[parity]),
                },
                wgpu::BindGroupEntry {
                    binding: 9,
                    resource: rest.as_entire_binding(),
                },
            ],
        })
    };
    let bands_state: Vec<Band> = liquid_bands
        .iter()
        .map(|&band| {
            let state_uniform = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("Neural Fluids Liquid Params"),
                size: std::mem::size_of::<LiquidParams>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let pos_a = particle("Neural Fluids Liquid Positions A");
            let pos_b = particle("Neural Fluids Liquid Positions B");
            let vel = particle("Neural Fluids Liquid Velocities");
            let rest = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("Neural Fluids Liquid Rest Density"),
                size: 8,
                usage: wgpu::BufferUsages::STORAGE,
                mapped_at_creation: false,
            });
            let groups = [
                group(&state_uniform, &pos_a, &pos_b, &vel, &rest, 0),
                group(&state_uniform, &pos_a, &pos_b, &vel, &rest, 1),
            ];
            let _ = band;
            Band {
                pos_a,
                pos_b,
                vel,
                rest,
                uniform: state_uniform,
                groups,
                spawned: false,
                signature: (count, radius),
            }
        })
        .collect();
    *slot = Some(Liquid {
        pipelines,
        bands: bands_state,
        grid,
        splat,
        side,
        count,
        liquid_bands: liquid_bands.to_vec(),
    });
}

/// Steps every liquid band into the simulation's write texture: spawn and
/// rest where a band is new, then predict, the grid, the constraint's passes,
/// finalise, and the splat's upload. `parity` is the write texture's index in
/// the ping-pong pair.
pub fn step(
    slot: &mut Option<Liquid>,
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    dt: f32,
    viscosity: f32,
    radius: f32,
    fill: f32,
    parity: usize,
    side: u32,
    bands: u32,
) {
    let Some(liquid) = slot.as_mut() else {
        return;
    };
    let count = liquid.count;
    // The pipelines are cloned out so the dispatch closure borrows nothing of
    // `liquid` itself (the loop below takes mutable bands).
    let pipelines = liquid.pipelines.clone();
    for (n, &band) in liquid.liquid_bands.iter().enumerate() {
        let Some(state) = liquid.bands.get(n) else {
            continue;
        };
        queue.write_buffer(
            &state.uniform,
            0,
            bytemuck::bytes_of(&LiquidParams {
                side,
                bands,
                band,
                dt,
                h_visc: [radius, fill, viscosity, 1.0],
                gravity: [0.0; 4],
                count,
                _pad: [0; 7],
            }),
        );
    }
    let mut cmds = device.create_command_encoder(&Default::default());
    {
        let mut pass = cmds.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("Neural Fluids Liquid"),
            timestamp_writes: None,
        });
        let cells = crate::MAX_GRID_SIDE;
        let mut dispatch = |index: usize, state: &Band, groups: u32, height: u32, depth: u32| {
            pass.set_pipeline(&pipelines[index]);
            pass.set_bind_group(0, &state.groups[parity], &[]);
            pass.dispatch_workgroups(groups, height, depth);
        };
        for (n, &band) in liquid.liquid_bands.iter().enumerate() {
            let Some(state) = liquid.bands.get_mut(n) else {
                continue;
            };
            let _ = band;
            if !state.spawned {
                dispatch(0, state, count.div_ceil(64), 1, 1);
                dispatch(1, state, 1, 1, 1);
                state.spawned = true;
            }
            // The step: predict, the grid, the constraint, finalise, the
            // splat and its upload.
            dispatch(3, state, count.div_ceil(64), 1, 1);
            dispatch(2, state, (cells * cells * cells / 64) as u32, 1, 1);
            dispatch(4, state, count.div_ceil(64), 1, 1);
            for _ in 0..crate::PBF_ITERATIONS {
                dispatch(5, state, count.div_ceil(64), 1, 1);
            }
            dispatch(6, state, count.div_ceil(64), 1, 1);
            dispatch(
                7,
                state,
                (side as u64 * side as u64 * side as u64 / 64) as u32,
                1,
                1,
            );
            dispatch(8, state, count.div_ceil(64), 1, 1);
            let tiles = (side / 4).max(1);
            dispatch(9, state, tiles, tiles, (bands * side / 4).max(1));
        }
    }
    queue.submit([cmds.finish()]);
}