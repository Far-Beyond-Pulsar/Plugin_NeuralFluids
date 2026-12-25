//! `cargo run --release -p nf_solver --example collider_cost [N ...]`: GPU time (timestamp queries) of the
//! stage that voxelises the colliders (`cells + faces`) of a 128^3 gas with N static spheres, rounds
//! interleaved across the counts, the median of each. Default counts 0 1 16 64 256.
use nf_solver::*;

struct Lcg(u64);
impl Lcg {
    fn next(&mut self) -> f32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((self.0 >> 40) as f32) / (1u64 << 24) as f32
    }
}

fn system(gpu: &std::sync::Arc<nf_core::Gpu>, n: usize) -> FluidSystem {
    let side = 128u32;
    let dx = 1.0 / side as f32;
    let mut cfg = FluidConfig::new([side; 3], dx);
    cfg.species = vec![Species::new("smoke", 0.8)];
    cfg.substeps = Some(1);
    cfg.projection = ProjectionKind::Multigrid {
        vcycles: 1,
        pre: 2,
        post: 2,
    };
    let mut rng = Lcg(7);
    let mut colliders = Vec::with_capacity(n);
    for _ in 0..n {
        let c = [
            0.1 + 0.8 * rng.next(),
            0.1 + 0.8 * rng.next(),
            0.1 + 0.8 * rng.next(),
        ];
        colliders.push(Collider::fixed(Shape::Sphere {
            center: c,
            radius: 4.0 * dx,
        }));
    }
    cfg.colliders = colliders;
    FluidSystem::new(gpu, cfg)
}

fn main() {
    let gpu = nf_core::Gpu::new().expect("no adapter");
    assert!(gpu.timestamps, "needs timestamp queries");
    let counts: Vec<usize> = {
        let args: Vec<usize> = std::env::args()
            .skip(1)
            .filter_map(|a| a.parse().ok())
            .collect();
        if args.is_empty() {
            vec![0, 1, 16, 64, 256]
        } else {
            args
        }
    };
    println!(
        "adapter {} (other processes may share the GPU)",
        gpu.adapter_name
    );
    let mut systems: Vec<FluidSystem> = counts.iter().map(|&n| system(&gpu, n)).collect();
    for s in &mut systems {
        for _ in 0..3 {
            s.step(0.01);
        }
    }
    let mut samples: Vec<Vec<f64>> = vec![Vec::new(); counts.len()];
    for _round in 0..7 {
        for (i, s) in systems.iter_mut().enumerate() {
            for _ in 0..5 {
                samples[i].push(s.step_timed(0.01).cells_faces_ms);
            }
        }
    }
    for (n, mut v) in counts.iter().zip(samples) {
        v.sort_by(|a, b| a.partial_cmp(b).unwrap());
        println!(
            "{n:4} colliders: cells+faces median {:.4} ms (min {:.4}, max {:.4}, {} samples)",
            v[v.len() / 2],
            v[0],
            v[v.len() - 1],
            v.len()
        );
    }
}
