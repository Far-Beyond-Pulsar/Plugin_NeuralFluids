//! (3) Projection accuracy vs GPU ms on real solver states (closed loop, as `nf_solver/examples/neural_equal_time.rs`).
//! Each scene is stepped 100 times with the projection under test; every 10 steps the accuracy of that projection is
//! measured on the live state (max|div|/max|D| after the projection, L2 residual relative to |D|); the time is the
//! whole projection stage (divergence + solve + gradient) by timestamps on the final state, 60 runs after a warm-up.
//! Two passes over all configurations (A,B,A,B...) are averaged for the time.
use crate::*;
use nf_core::GpuTimer;
use nf_neural::net::Net;
use nf_solver::neural::*;
use nf_solver::*;
use std::fmt::Write as _;
use std::sync::Arc;

#[derive(Clone)]
struct Cfg {
    group: &'static str,
    label: String,
    kind: ProjectionKind,
    /// 0 none, 1 budget net, 2 large net
    net: u8,
    mg: Option<(u32, u32, u32)>,
}

fn configs() -> Vec<Cfg> {
    let mut v = vec![Cfg { group: "overhead", label: "div+grad only".into(), kind: ProjectionKind::Jacobi { iters: 0 }, net: 0, mg: None }];
    for it in [4u32, 8, 16, 32, 64, 128] {
        v.push(Cfg { group: "jacobi", label: format!("Jacobi {it}"), kind: ProjectionKind::Jacobi { iters: it }, net: 0, mg: None });
    }
    for it in [1u32, 2, 4, 8, 16, 32] {
        v.push(Cfg { group: "rbgs", label: format!("RBGS {it}"), kind: ProjectionKind::Rbgs { iters: it }, net: 0, mg: None });
    }
    for n in [1u32, 2, 3, 4] {
        v.push(Cfg { group: "multigrid_v22", label: format!("MG {n}xV(2,2)"), kind: ProjectionKind::Multigrid { vcycles: n, pre: 2, post: 2 }, net: 0, mg: None });
    }
    for n in [1u32, 2, 3, 4] {
        v.push(Cfg { group: "multigrid_v11", label: format!("MG {n}xV(1,1)"), kind: ProjectionKind::Multigrid { vcycles: n, pre: 1, post: 1 }, net: 0, mg: None });
    }
    for k in [0u32, 1, 2, 4, 8] {
        v.push(Cfg { group: "neural", label: format!("Neural+{k} RBGS"), kind: ProjectionKind::Neural { polish_sweeps: k }, net: 1, mg: None });
    }
    for k in [0u32, 2, 4] {
        v.push(Cfg { group: "neural_large", label: format!("NeuralLarge+{k} RBGS"), kind: ProjectionKind::Neural { polish_sweeps: k }, net: 2, mg: None });
    }
    for (a, b, c) in [(1u32, 2u32, 2u32), (1, 1, 1), (2, 1, 1)] {
        v.push(Cfg { group: "neural_mg", label: format!("Neural+{a}xV({b},{c})"), kind: ProjectionKind::Neural { polish_sweeps: 0 }, net: 1, mg: Some((a, b, c)) });
    }
    v.push(Cfg { group: "exact", label: "Exact PCG".into(), kind: ProjectionKind::Exact, net: 0, mg: None });
    v
}

type Build = fn(&Arc<Gpu>, [u32; 3]) -> FluidSystem;

fn scenes_for(n: u32) -> Vec<(&'static str, Build, f32, [u32; 3])> {
    let (p, q) = if n == 64 { ([96, 32, 32], [96, 64, 16]) } else { ([128, 64, 64], [128, 96, 32]) };
    vec![
        ("smoke_plume", scenes::smoke_plume, 0.02, [n, n, n]),
        ("hot_plume", scenes::hot_plume, 0.02, [n, n, n]),
        ("rayleigh_taylor", scenes::rayleigh_taylor, 0.005, [n, n, n]),
        ("vortex_ring", scenes::vortex_ring, 0.02, [n, n, n]),
        ("pillars", scenes::pillars, 0.02, p),
        ("gas_pour", scenes::gas_pour, 0.02, q),
    ]
}

fn time_projection(s: &mut FluidSystem, reps: usize) -> Vec<f64> {
    let gpu = s.gpu.clone();
    for _ in 0..150 {
        let mut enc = gpu.device.create_command_encoder(&Default::default());
        s.proj.encode(&mut enc, &s.g).unwrap();
        gpu.queue.submit([enc.finish()]);
    }
    gpu.sync();
    let mut timer = GpuTimer::new(&gpu, 2);
    let mut v = vec![];
    for i in 0..reps + 3 {
        timer.reset();
        let mut enc = gpu.device.create_command_encoder(&Default::default());
        timer.mark(&mut enc);
        s.proj.encode(&mut enc, &s.g).unwrap();
        timer.mark(&mut enc);
        timer.resolve(&mut enc);
        gpu.queue.submit([enc.finish()]);
        let t = timer.read(&gpu);
        if i >= 3 {
            if let Some(t) = t.first() {
                v.push(*t);
            }
        }
    }
    v
}

struct Acc {
    div: Vec<f64>,
    l2: Vec<f64>,
    mres: Vec<f64>,
}

fn prepare(gpu: &Arc<Gpu>, build: Build, dims: [u32; 3], c: &Cfg, budget: &Net, large: &Net) -> FluidSystem {
    let mut s = build(gpu, dims);
    s.set_projection(c.kind);
    match c.net {
        1 => s.proj.install_neural(budget).unwrap(),
        2 => s.proj.install_neural(large).unwrap(),
        _ => {}
    }
    s.proj.neural_mg = c.mg;
    s
}

pub fn run(gpu: &Arc<Gpu>) {
    let budget = Net::from_bytes(EMBEDDED_BUDGET).unwrap();
    let large = Net::from_bytes(EMBEDDED_LARGE).unwrap();
    let cfgs = configs();
    let mut csv = Csv::new("projection_pareto", gpu);
    csv.comment("closed loop on real solver states, 4 cubic scenes (smoke plume, hot plume, Rayleigh-Taylor, vortex ring) for the Pareto rows; 6 scenes in raw/closed_loop_final.csv.\nresidual_rel = geometric mean over scenes of the median (over 10 samples every 10 steps) of the relative L2 residual |Aq-D|/|D| after the projection; div_rel = same for max|div|/max|D|. ms_median = mean over scenes of the median GPU ms of div+solve+gradient (timestamps, 60 runs x 2 passes). Pareto rows exclude div+grad only (reported as bench projection_overhead).");
    let mut raw = String::from("group,label,kind,net,grid,scene,steps,ms_median,ms_min,ms_max,ms_p95,div_over_maxD_median,div_over_maxD_p95,l2_res_median,l2_res_p95,maxres_over_maxD_median,gpu_util_before\n");
    for tier in [64u32, 128] {
        let bench = if tier == 64 { "projection_pareto" } else { "projection_pareto_128" };
        let (ub, _) = quiet(gpu, &format!("pareto {tier}"));
        // [scene][config] -> (accuracy, times of pass 1 and pass 2)
        let sc = scenes_for(tier);
        let mut accs: Vec<Vec<Option<Acc>>> = vec![];
        let mut times: Vec<Vec<Vec<f64>>> = vec![vec![vec![]; cfgs.len()]; sc.len()];
        for pass in 0..2 {
            for (si, (name, build, dt, dims)) in sc.iter().enumerate() {
                if pass == 0 {
                    accs.push((0..cfgs.len()).map(|_| None).collect());
                }
                eprintln!("=== pass {pass} {name} {dims:?}");
                for (ci, c) in cfgs.iter().enumerate() {
                    let mut s = prepare(gpu, *build, *dims, c, &budget, &large);
                    let (mut div, mut l2, mut mres) = (vec![], vec![], vec![]);
                    for k in 1..=100 {
                        s.step(*dt);
                        if pass == 0 && k % 10 == 0 {
                            let st = s.proj.residual(&s.g);
                            let md = st.max_d.max(1e-20) as f64;
                            div.push(st.max_div_after as f64 / md);
                            l2.push(st.l2_residual / st.l2_d.max(1e-20));
                            mres.push(st.max_residual as f64 / md);
                        }
                    }
                    gpu.sync();
                    let t = time_projection(&mut s, 60);
                    times[si][ci].extend(t);
                    if pass == 0 {
                        accs[si][ci] = Some(Acc { div, l2, mres });
                    }
                }
            }
        }
        let ua = gpu_util(3);
        // aggregate
        let mut overhead = vec![f64::NAN; sc.len()];
        for (ci, c) in cfgs.iter().enumerate() {
            if c.group == "overhead" {
                for si in 0..sc.len() {
                    overhead[si] = pct(&times[si][ci], 0.5);
                }
            }
        }
        for (ci, c) in cfgs.iter().enumerate() {
            let (mut ms, mut d, mut r, mut mr) = (vec![], vec![], vec![], vec![]);
            for (si, (name, _, _, dims)) in sc.iter().enumerate() {
                let t = &times[si][ci];
                let a = accs[si][ci].as_ref().unwrap();
                let (dm, lm, mm) = (pct(&a.div, 0.5), pct(&a.l2, 0.5), pct(&a.mres, 0.5));
                writeln!(raw, "{},\"{}\",\"{:?}\",{},{}x{}x{},{},100,{:.4},{:.4},{:.4},{:.4},{:.4e},{:.4e},{:.4e},{:.4e},{:.4e},{}", c.group, c.label, c.kind, c.net, dims[0], dims[1], dims[2], name, pct(t, 0.5), pct(t, 0.0), pct(t, 1.0), pct(t, 0.95), dm, pct(&a.div, 0.95), lm, pct(&a.l2, 0.95), mm, ub).unwrap();
                if si < 4 {
                    ms.push(pct(t, 0.5));
                    d.push(dm);
                    r.push(lm);
                    mr.push(mm);
                }
            }
            let (ms_m, div_m, l2_m) = (mean(&ms), gmean(&d), gmean(&r));
            let v = c.label.as_str();
            if c.group == "overhead" {
                csv.row("projection_overhead", "div_grad_only", &format!("n{tier}"), "ms_median", ms_m, "ms");
                continue;
            }
            csv.row(bench, c.group, v, "ms_median", ms_m, "ms");
            csv.row(bench, c.group, v, "residual_rel", l2_m, "|Aq-D|/|D|");
            csv.row(bench, c.group, v, "div_rel", div_m, "max|div|/max|D|");
            csv.row(bench, c.group, v, "maxres_rel", gmean(&mr), "max|Aq-D|/max|D|");
            csv.row(bench, c.group, v, "solve_ms_median", ms_m - mean(&overhead[..4]), "ms");
            csv.util(bench, c.group, v, ub, ua);
            eprintln!("{tier}^3 {:22} {ms_m:7.3} ms  div/|D| {div_m:.2e}  l2 {l2_m:.2e}", c.label);
        }
        csv.save();
    }
    std::fs::write(out_dir().join("raw/closed_loop_final.csv"), raw).unwrap();
}
