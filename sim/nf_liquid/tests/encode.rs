//! The recording seam: several liquid steps in one submission (the engine's path) run exactly what one
//! submission per step runs, kinematic colliders included (each step has its own collider pose block).
use nf_core::Gpu;
use nf_liquid::*;
use std::sync::{Arc, OnceLock};

static G: OnceLock<Option<Arc<Gpu>>> = OnceLock::new();
fn gpu() -> Option<Arc<Gpu>> {
    G.get_or_init(Gpu::new).clone()
}

fn dam(gpu: &Arc<Gpu>) -> LiquidSystem {
    let dims = [24u32, 16, 12];
    let dx = 0.05;
    let mut c = LiquidConfig::new(dims, dx);
    c.capacity = dims[0] * dims[1] * dims[2] * 8;
    c.substeps = Substeps::Fixed(2);
    let d = c.domain();
    c.colliders = vec![Collider::moving(
        Shape::Sphere {
            center: [0.75 * d[0], 0.3 * d[1], 0.5 * d[2]],
            radius: 0.12,
        },
        [-0.5, 0.0, 0.0],
    )];
    c.emitters = vec![LiquidEmitter::stream(
        [0.5 * d[0], 0.8 * d[1], 0.5 * d[2]],
        [0.0, -1.0, 0.0],
        0.05,
        1.0,
        0,
        dx,
        8,
    )];
    let mut s = LiquidSystem::new(gpu, c);
    s.seed_box([0.0; 3], [0.35 * d[0], 0.6 * d[1], d[2]], 0, [0.0; 3]);
    s
}

#[test]
fn several_liquid_steps_in_one_submission_equal_one_submission_each() {
    let Some(gpu) = gpu() else { return };
    let mut a = dam(&gpu);
    let mut b = dam(&gpu);
    for _ in 0..6 {
        a.step(1.0 / 60.0);
    }
    for _ in 0..2 {
        b.begin_submit();
        let mut enc = gpu.device.create_command_encoder(&Default::default());
        for _ in 0..3 {
            b.encode_step(&mut enc, 1.0 / 60.0);
        }
        gpu.queue.submit([enc.finish()]);
    }
    let (pa, pb) = (a.read_particles(), b.read_particles());
    assert_eq!(pa.len(), pb.len());
    let differ = pa
        .iter()
        .zip(&pb)
        .filter(|(x, y)| {
            x.iter()
                .zip(y.iter())
                .any(|(u, v)| u.to_bits() != v.to_bits())
        })
        .count();
    println!("{} particles, {differ} differ", pa.len());
    assert!(pa.len() > 1000);
    assert_eq!(differ, 0, "the batched submissions ran different commands");
}
