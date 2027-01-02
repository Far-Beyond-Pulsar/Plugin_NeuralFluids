//! `cargo run --release -p nf_liquid --example dump_liquid_cases` : projection cases from liquid scenes
//! -> `sim/out/dumps/liq_<scene>_<WxHxD>_s<step>.nfpc` and `MANIFEST_liquid.txt`.
//! The scene runs with one sub-step of 1/240 s per step (same sub-step as the default 2 x 1/240). After a step,
//! the pre-projection velocity is recovered from the projected one (`u = u' - beta (q_hi - q_lo)`, the same `q`
//! the solver used), `q_prev` is the warm start the solver had (`g.q` before the step), `q_ref` an Exact solve
//! of that case. Reported in the log: the residual of the solver's own `q` against the recovered D (a check that
//! the recovery is right: ~1e-2 for 2 x V(2,2), ~1 if it were wrong).

#![expect(clippy::disallowed_methods)]

use nf_liquid::*;
use nf_solver::casedump::*;
use nf_solver::*;
use std::io::Write;
use std::path::PathBuf;

fn main() {
    let gpu = nf_core::Gpu::new().expect("no adapter");
    let out = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../out/dumps");
    std::fs::create_dir_all(&out).unwrap();
    let configs: [(&str, f32); 5] = [
        ("dam_column_box", 0.6667),
        ("dam_column_box", 1.0),
        ("pour_ball_tank", 1.0),
        ("water_honey_pour", 1.0),
        ("slosh_steps", 1.0),
    ];
    let ncase = 30u32;
    let mut manifest = std::fs::File::create(out.join("MANIFEST_liquid.txt")).unwrap();
    writeln!(manifest, "{MANIFEST_HEADER}").unwrap();
    let mut total = 0u64;
    for (name, scale) in configs {
        let mut sc = nf_liquid::scenes::build(&gpu, name, scale);
        sc.sys.cfg.substeps = Substeps::Fixed(1);
        sc.info.dt = 1.0 / 240.0;
        let dims = sc.sys.cfg.dims;
        assert!(
            dims.iter().all(|d| d % 8 == 0),
            "{name} dims {dims:?} not divisible by 8"
        );
        let steps = sc.info.frames * sc.info.steps_per_frame * 2;
        let at: Vec<u32> = (0..ncase).map(|i| 4 + (i * (steps - 4)) / ncase).collect();
        let n = (dims[0] * dims[1] * dims[2]) as usize;
        let fc = face_counts(dims);
        let mut g2 = MacBuffers::new(&gpu, dims);
        g2.singular = false;
        let mut proj = Projection::new(&gpu, dims, ProjectionKind::Exact);
        let mut worst_own = 0.0f64;
        for step in 1..=steps {
            let cap = at.contains(&step);
            let q_pre: Vec<f32> = if cap {
                gpu.read(&sc.sys.g.q, n)
            } else {
                vec![]
            };
            sc.step();
            if !cap {
                continue;
            }
            let g = &sc.sys.g;
            let lab: Vec<u32> = gpu.read(&g.label, n);
            let (bx, by, bz): (Vec<f32>, Vec<f32>, Vec<f32>) = (
                gpu.read(&g.bx, fc[0]),
                gpu.read(&g.by, fc[1]),
                gpu.read(&g.bz, fc[2]),
            );
            let (mut u, mut v, mut w): (Vec<f32>, Vec<f32>, Vec<f32>) = (
                gpu.read(&g.u, fc[0]),
                gpu.read(&g.v, fc[1]),
                gpu.read(&g.w, fc[2]),
            );
            let q: Vec<f32> = gpu.read(&g.q, n);
            let [nx, ny, nz] = dims.map(|d| d as usize);
            let qa = |x: isize, y: isize, z: isize| -> f32 {
                if x < 0
                    || y < 0
                    || z < 0
                    || x >= nx as isize
                    || y >= ny as isize
                    || z >= nz as isize
                {
                    0.0
                } else {
                    q[x as usize + nx * (y as usize + ny * z as usize)]
                }
            };
            for z in 0..nz {
                for y in 0..ny {
                    for x in 0..=nx {
                        let f = x + (nx + 1) * (y + ny * z);
                        if bx[f] > 0.0 {
                            u[f] -= bx[f]
                                * (qa(x as isize, y as isize, z as isize)
                                    - qa(x as isize - 1, y as isize, z as isize));
                        }
                    }
                }
            }
            for z in 0..nz {
                for y in 0..=ny {
                    for x in 0..nx {
                        let f = x + nx * (y + (ny + 1) * z);
                        if by[f] > 0.0 {
                            v[f] -= by[f]
                                * (qa(x as isize, y as isize, z as isize)
                                    - qa(x as isize, y as isize - 1, z as isize));
                        }
                    }
                }
            }
            for z in 0..=nz {
                for y in 0..ny {
                    for x in 0..nx {
                        let f = x + nx * (y + ny * z);
                        if bz[f] > 0.0 {
                            w[f] -= bz[f]
                                * (qa(x as isize, y as isize, z as isize)
                                    - qa(x as isize, y as isize, z as isize - 1));
                        }
                    }
                }
            }
            gpu.upload(&g2.label, &lab);
            gpu.upload(&g2.bx, &bx);
            gpu.upload(&g2.by, &by);
            gpu.upload(&g2.bz, &bz);
            gpu.upload(&g2.u, &u);
            gpu.upload(&g2.v, &v);
            gpu.upload(&g2.w, &w);
            gpu.upload(&g2.q, &q_pre);
            let file = format!(
                "liq_{name}_{}x{}x{}_s{step}.nfpc",
                dims[0], dims[1], dims[2]
            );
            dump_with_exact_ref(&gpu, &g2, &mut proj, &out.join(&file)).unwrap();
            let mut c = read_case_file(&out.join(&file)).unwrap();
            // the solver's own q against the recovered D
            let own = {
                let save = std::mem::replace(&mut c.q_ref, q.clone());
                let r = case_stat(&c).res_ref;
                c.q_ref = save;
                r
            };
            worst_own = worst_own.max(own);
            total += std::fs::metadata(out.join(&file)).unwrap().len();
            writeln!(
                manifest,
                "{}",
                manifest_line(&file, "liquid", name, step as u64, sc.sys.time, &c)
            )
            .unwrap();
        }
        println!("{name} {dims:?}: {ncase} cases, solver's own residual vs recovered D (worst) {worst_own:.2e}, total {:.1} MB", total as f64 / 1e6);
    }
}
