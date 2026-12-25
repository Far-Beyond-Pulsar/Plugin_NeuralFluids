//! Stage timings of one sub-step: `cargo run -p nf_liquid --release --example liquid_bench` (GPU shared: provisional).
use nf_core::Gpu;
use nf_liquid::*;

fn main() {
    let gpu = Gpu::new().expect("gpu");
    println!("adapter {}", gpu.adapter_name);
    for dims in [[64u32, 64, 64], [128, 64, 64]] {
        for (name, proj) in [
            (
                "MG 2xV(2,2)",
                ProjectionKind::Multigrid {
                    vcycles: 2,
                    pre: 2,
                    post: 2,
                },
            ),
            (
                "MG 1xV(2,2)",
                ProjectionKind::Multigrid {
                    vcycles: 1,
                    pre: 2,
                    post: 2,
                },
            ),
        ] {
            let dx = 2.0 / dims[0] as f32;
            let mut c = LiquidConfig::new(dims, dx);
            c.projection = proj;
            c.capacity = dims[0] * dims[1] * dims[2] * 5;
            let mut s = LiquidSystem::new(&gpu, c);
            let d = s.cfg.domain();
            // a dam (a third of the length, 60 % of the height): the half-full tank in motion
            s.seed_box([0.0; 3], [d[0] * 0.45, d[1] * 0.6, d[2]], 0, [0.0; 3]);
            for _ in 0..40 {
                s.step(1.0 / 120.0);
            }
            let t = s.time_stages(1.0 / 240.0, 20);
            let v = s.alive_count();
            println!(
                "{:?} {name}: {} particles ({:.1} per cell of the grid): p2g {:.2} ms, grid {:.2}, viscosity {:.2}, projection {:.2}, g2p {:.2}; one sub-step {:.2} ms",
                dims, v, v as f32 / (dims[0] * dims[1] * dims[2]) as f32, t.p2g_ms, t.grid_ms, t.viscosity_ms, t.project_ms, t.g2p_ms, t.substep_ms
            );
        }
    }
}
