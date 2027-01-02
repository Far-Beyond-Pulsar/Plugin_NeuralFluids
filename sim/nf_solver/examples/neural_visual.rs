//! `cargo run --release -p nf_solver --example neural_visual` : the same smoke plume (64^3, same emitter and
//! seed-free setup) simulated with different projections at about equal GPU time, compared with the Exact solve:
//! slice images (`sim/out/bench/visual_<scene>.png`, one row per method, columns = times) and
//! `sim/out/bench/visual_<scene>.csv` with smoke mass, field difference to Exact, grid-scale noise.

#![expect(clippy::disallowed_methods)]

use nf_core::Gpu;
use nf_neural::net::Net;
use nf_solver::imgdump::*;
use nf_solver::neural::*;
use nf_solver::*;
use std::io::Write;

struct M {
    name: &'static str,
    kind: ProjectionKind,
    net: bool,
    mg: Option<(u32, u32, u32)>,
}

fn noise(c: &[[f32; 4]], d: [usize; 3]) -> f64 {
    // mean |c - mean of the 6 neighbours| over cells with smoke nearby: grid-scale roughness
    let (mut s, mut n) = (0.0f64, 0usize);
    for z in 1..d[2] - 1 {
        for y in 1..d[1] - 1 {
            for x in 1..d[0] - 1 {
                let i = x + d[0] * (y + d[1] * z);
                let nb = (c[i - 1][0]
                    + c[i + 1][0]
                    + c[i - d[0]][0]
                    + c[i + d[0]][0]
                    + c[i - d[0] * d[1]][0]
                    + c[i + d[0] * d[1]][0])
                    / 6.0;
                if c[i][0] > 0.02 || nb > 0.02 {
                    s += (c[i][0] - nb).abs() as f64;
                    n += 1;
                }
            }
        }
    }
    s / n.max(1) as f64
}

fn main() {
    let gpu = Gpu::new().expect("no adapter");
    let budget = Net::from_bytes(EMBEDDED_BUDGET).unwrap();
    let scene = std::env::args().nth(1).unwrap_or("smoke_plume".into());
    let dims = [64u32, 64, 64];
    let build = |g: &std::sync::Arc<Gpu>| match scene.as_str() {
        "vortex_ring" => scenes::vortex_ring(g, dims),
        "hot_plume" => scenes::hot_plume(g, dims),
        _ => scenes::smoke_plume(g, dims),
    };
    let methods = [
        M {
            name: "Exact (PCG, reference)",
            kind: ProjectionKind::Exact,
            net: false,
            mg: None,
        },
        M {
            name: "MG 2xV(2,2)",
            kind: ProjectionKind::Multigrid {
                vcycles: 2,
                pre: 2,
                post: 2,
            },
            net: false,
            mg: None,
        },
        M {
            name: "MG 1xV(2,2)",
            kind: ProjectionKind::Multigrid {
                vcycles: 1,
                pre: 2,
                post: 2,
            },
            net: false,
            mg: None,
        },
        M {
            name: "RBGS 32",
            kind: ProjectionKind::Rbgs { iters: 32 },
            net: false,
            mg: None,
        },
        M {
            name: "Jacobi 32",
            kind: ProjectionKind::Jacobi { iters: 32 },
            net: false,
            mg: None,
        },
        M {
            name: "RBGS 8",
            kind: ProjectionKind::Rbgs { iters: 8 },
            net: false,
            mg: None,
        },
        M {
            name: "Jacobi 8",
            kind: ProjectionKind::Jacobi { iters: 8 },
            net: false,
            mg: None,
        },
        M {
            name: "Neural+2 RBGS",
            kind: ProjectionKind::Neural { polish_sweeps: 2 },
            net: true,
            mg: None,
        },
        M {
            name: "Neural+8 RBGS",
            kind: ProjectionKind::Neural { polish_sweeps: 8 },
            net: true,
            mg: None,
        },
        M {
            name: "Neural+1xV(1,1)",
            kind: ProjectionKind::Neural { polish_sweeps: 0 },
            net: true,
            mg: Some((1, 1, 1)),
        },
    ];
    let (dt, total_steps, snaps) = (0.02f32, 150usize, [50usize, 100, 150]);
    let d = dims.map(|x| x as usize);
    let mut ref_fields: Vec<Vec<[f32; 4]>> = vec![];
    let mut rows = vec![];
    let out = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../out/bench");
    std::fs::create_dir_all(&out).unwrap();
    let mut csv = std::fs::File::create(out.join(format!("visual_{scene}.csv"))).unwrap();
    writeln!(csv, "method,t_s,smoke_mass,mass_vs_exact,rel_l2_diff_vs_exact,grid_noise,noise_vs_exact,max_div_over_maxD").unwrap();
    for m in &methods {
        let mut s = build(&gpu);
        s.set_projection(m.kind);
        if m.net {
            s.proj.install_neural(&budget).unwrap();
        }
        s.proj.neural_mg = m.mg;
        let mut row = vec![];
        for step in 1..=total_steps {
            s.step(dt);
            if let Some(si) = snaps.iter().position(|&k| k == step) {
                let c = s.read_species();
                let mass: f64 = c.iter().map(|v| v[0] as f64).sum();
                let nz = noise(&c, d);
                let st = s.proj.residual(&s.g);
                if m.name.starts_with("Exact") {
                    ref_fields.push(c.clone());
                }
                let r = &ref_fields[si];
                let (num, den) = c.iter().zip(r).fold((0.0f64, 0.0f64), |(a, b), (x, y)| {
                    (
                        a + ((x[0] - y[0]) as f64).powi(2),
                        b + (y[0] as f64).powi(2),
                    )
                });
                let rmass: f64 = r.iter().map(|v| v[0] as f64).sum();
                let rn = noise(r, d);
                writeln!(
                    csv,
                    "\"{}\",{:.2},{mass:.2},{:.4},{:.4},{nz:.5},{:.3},{:.3e}",
                    m.name,
                    step as f32 * dt,
                    mass / rmass,
                    (num / den.max(1e-30)).sqrt(),
                    nz / rn,
                    st.max_div_after / st.max_d.max(1e-20)
                )
                .unwrap();
                row.push(species_slice(&s, 2, d[2] / 2, 1.0));
            }
        }
        rows.push(row);
        eprintln!("{} done", m.name);
    }
    save_rows(&out.join(format!("visual_{scene}.png")), &rows, 3).unwrap();
}
