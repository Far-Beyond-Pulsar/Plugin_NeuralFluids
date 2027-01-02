//! `cargo run --release -p nf_solver --example bench` : per-stage and per-projection-kind GPU times (submit+sync
//! wall clock, mean over 20 back-to-back submissions, median of 5 repeats) and the divergence left after 40 steps.
use nf_solver::*;

fn median(v: &mut [f64]) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

fn main() {
    let gpu = nf_core::Gpu::new().expect("no adapter");
    println!(
        "adapter {} (other processes may share the GPU: provisional numbers)",
        gpu.adapter_name
    );
    let kinds = [
        ("Jacobi 20", ProjectionKind::Jacobi { iters: 20 }),
        ("RBGS 20", ProjectionKind::Rbgs { iters: 20 }),
        (
            "MG 1xV(2,2)",
            ProjectionKind::Multigrid {
                vcycles: 1,
                pre: 2,
                post: 2,
            },
        ),
        (
            "MG 2xV(2,2)",
            ProjectionKind::Multigrid {
                vcycles: 2,
                pre: 2,
                post: 2,
            },
        ),
        (
            "MG 2xV(1,1)",
            ProjectionKind::Multigrid {
                vcycles: 2,
                pre: 1,
                post: 1,
            },
        ),
        (
            "MG 3xV(1,1)",
            ProjectionKind::Multigrid {
                vcycles: 3,
                pre: 1,
                post: 1,
            },
        ),
        (
            "MG 4xV(2,2)",
            ProjectionKind::Multigrid {
                vcycles: 4,
                pre: 2,
                post: 2,
            },
        ),
        ("Exact (PCG)", ProjectionKind::Exact),
    ];
    for n in [64u32, 128] {
        println!("\n=== {n}^3 ===");
        for (name, kind) in kinds {
            let mut s = scenes::smoke_plume(&gpu, [n, n, n]);
            s.cfg.substeps = Some(1);
            s.cfg.vorticity = 0.0;
            s.set_projection(kind);
            let mut rep: Vec<StageTimes> = vec![];
            for _ in 0..40 {
                s.step(0.02);
            }
            let st = s.proj.residual(&s.g);
            let ratio = st.max_div_after / st.max_d.max(1e-12);
            for _ in 0..5 {
                rep.push(s.time_stages(0.02, 20));
            }
            let m = |f: fn(&StageTimes) -> f64| median(&mut rep.iter().map(f).collect::<Vec<_>>());
            println!(
                "{name:12} project {:7.3} ms | advect {:6.3} cells+faces {:6.3} forces {:6.3} | step total {:7.3} ms | div/|D| after 40 steps {:.2e} | dispatches {:?}",
                m(|t| t.project_ms), m(|t| t.advect_ms), m(|t| t.cells_faces_ms), m(|t| t.forces_ms), m(|t| t.total_ms), ratio, s.dispatch_counts()
            );
        }
        // confinement + viscosity extra stage
        let mut s = scenes::smoke_plume(&gpu, [n, n, n]);
        s.cfg.substeps = Some(1);
        s.cfg.vorticity = 0.4;
        s.cfg.viscosity_iters = 8;
        s.cfg.species[0].viscosity = 1e-3;
        let mut rep = vec![];
        for _ in 0..5 {
            rep.push(s.time_stages(0.02, 20).forces_ms);
        }
        println!(
            "forces stage with vorticity confinement + 8 viscosity iterations: {:.3} ms",
            median(&mut rep)
        );
    }
}
