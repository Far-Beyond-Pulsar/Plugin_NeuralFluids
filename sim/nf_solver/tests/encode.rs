//! The recording seam: `encode_step` (several steps in one submission, the engine's path) runs exactly the
//! commands `step` runs, and the parameter arena keeps every step's parameters until the submit.
mod common;
use common::*;
use nf_solver::*;

fn plume_cfg(dims: [u32; 3], dx: f32) -> FluidConfig {
    let mut c = FluidConfig::new(dims, dx);
    let mut smoke = Species::new("smoke", 0.5);
    smoke.extinction = 2.0;
    c.species = vec![smoke];
    c.boundaries = Boundaries::open_top();
    c.substeps = Some(2);
    c.vorticity = 0.3;
    let w = dims[0] as f32 * dx;
    c.emitters = vec![Emitter {
        shape: Shape::Sphere {
            center: [0.5 * w, 0.15 * w, 0.5 * w],
            radius: 0.1 * w,
        },
        species: Some(0),
        fraction: 1.0,
        rate: 20.0,
        velocity: None,
    }];
    c.colliders = vec![Collider::fixed(Shape::Box {
        center: [0.5 * w, 0.6 * w, 0.5 * w],
        half: [0.12 * w, 0.03 * w, 0.12 * w],
    })];
    c
}

#[test]
fn several_steps_in_one_submission_equal_one_submission_each() {
    let Some(gpu) = gpu() else { return };
    let dims = [32u32, 48, 32];
    let dx = 1.0 / 32.0;
    let mut a = FluidSystem::with_pipes(&gpu, &pipes().unwrap(), plume_cfg(dims, dx));
    let mut b = FluidSystem::with_pipes(&gpu, &pipes().unwrap(), plume_cfg(dims, dx));
    for _ in 0..12 {
        a.step(1.0 / 60.0);
    }
    // four submissions of three steps each
    for _ in 0..4 {
        b.begin_submit();
        let mut enc = gpu.device.create_command_encoder(&Default::default());
        for _ in 0..3 {
            b.encode_step(&mut enc, 1.0 / 60.0).unwrap();
        }
        gpu.queue.submit([enc.finish()]);
    }
    let (ea, eb) = (a.read_extinction(), b.read_extinction());
    let differ = ea
        .iter()
        .zip(&eb)
        .filter(|(x, y)| x.to_bits() != y.to_bits())
        .count();
    let mass: f32 = ea.iter().sum();
    println!(
        "extinction sum {mass:.3}; {differ} of {} cells differ",
        ea.len()
    );
    assert!(mass > 1.0, "the emitter put smoke in");
    assert_eq!(differ, 0, "the batched submissions ran different commands");
    // the arena grew to one submission's need (three steps), in whole pages
    assert!(b.arena_bytes() >= a.arena_bytes());
    assert_eq!(b.arena_bytes() % kernels::PAGE_BYTES as u64, 0);
}

#[test]
fn encode_step_estimates_substeps_without_waiting() {
    let Some(gpu) = gpu() else { return };
    let dims = [24u32, 32, 24];
    let dx = 1.0 / 24.0;
    let mut cfg = plume_cfg(dims, dx);
    cfg.substeps = None;
    let mut s = FluidSystem::with_pipes(&gpu, &pipes().unwrap(), cfg);
    let mut most = 0;
    for _ in 0..40 {
        s.begin_submit();
        let mut enc = gpu.device.create_command_encoder(&Default::default());
        s.encode_step(&mut enc, 1.0 / 30.0).unwrap();
        gpu.queue.submit([enc.finish()]);
        // the host's poll (never waits): the read arrives when the GPU is done
        let _ = gpu.device.poll(wgpu::PollType::Poll);
        most = most.max(s.last_substeps);
    }
    gpu.sync();
    println!("max |u| seen {:.3} m/s, most sub-steps {most}", s.last_umax);
    assert!(s.last_umax > 0.0, "the max-velocity read arrived");
    assert!((1..=s.cfg.max_substeps).contains(&most));
    assert!(s.read_extinction().iter().all(|v| v.is_finite()));
}
