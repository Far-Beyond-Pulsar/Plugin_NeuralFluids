//! (1) Gas step time and fps vs grid size per projection kind, plume with sphere, sim only.
use crate::*;
use nf_neural::net::Net;
use nf_solver::neural::EMBEDDED_BUDGET;
use nf_solver::*;
use std::time::Instant;

pub const GRIDS: [u32; 6] = [32, 48, 64, 96, 128, 160];

pub fn kinds() -> Vec<(&'static str, ProjectionKind, bool)> {
    vec![
        ("jacobi", ProjectionKind::Jacobi { iters: 8 }, false),
        ("rbgs", ProjectionKind::Rbgs { iters: 16 }, false),
        ("multigrid_1x_v22", ProjectionKind::Multigrid { vcycles: 1, pre: 2, post: 2 }, false),
        ("multigrid_2x_v22", ProjectionKind::Multigrid { vcycles: 2, pre: 2, post: 2 }, false),
        ("neural_2_rbgs", ProjectionKind::Neural { polish_sweeps: 2 }, true),
        ("exact", ProjectionKind::Exact, false),
    ]
}

/// (per-step GPU ms from timestamps, pipelined wall ms per step)
fn one(gpu: &std::sync::Arc<Gpu>, n: u32, kind: ProjectionKind, net: bool, budget: &Net, steps: usize) -> (Vec<f64>, f64) {
    let mut s = scenes::smoke_plume(gpu, [n, n, n]);
    s.cfg.substeps = Some(1);
    s.set_projection(kind);
    if net {
        s.proj.install_neural(budget).unwrap();
    }
    // warm-up: pipelined, so the clocks ramp, plus the state develops
    for _ in 0..60 {
        s.step(0.02);
    }
    gpu.sync();
    let mut ms = Vec::with_capacity(steps);
    for _ in 0..steps {
        ms.push(s.step_timed(0.02).total_ms);
    }
    gpu.sync();
    let t0 = Instant::now();
    for _ in 0..steps {
        s.step(0.02);
    }
    gpu.sync();
    (ms, t0.elapsed().as_secs_f64() * 1e3 / steps as f64)
}

pub fn run(gpu: &std::sync::Arc<Gpu>) {
    let mut csv = Csv::new("step_vs_grid", gpu);
    csv.comment("plume with sphere (nf_solver::scenes::smoke_plume), dt 0.02, one sub-step, sim only. ms_*: GPU time per step from timestamps (one step per submit, synced); ms_pipelined: wall clock per step, submits pipelined, no per-step sync.\nrounds alternate the kinds (A,B,A,B...) and are averaged: ms_median = mean of the round medians, ms_min = min of mins, ms_max = max of maxes, ms_p95 = mean of round p95.");
    let budget = Net::from_bytes(EMBEDDED_BUDGET).unwrap();
    let kinds = kinds();
    for n in GRIDS {
        let (ub, ok) = quiet(gpu, &format!("step n{n}"));
        let rounds = if n >= 128 { 2 } else { 3 };
        let mut timed: Vec<Vec<Stats>> = vec![vec![]; kinds.len()];
        let mut piped: Vec<Vec<f64>> = vec![vec![]; kinds.len()];
        for _ in 0..rounds {
            for (i, (name, kind, net)) in kinds.iter().enumerate() {
                let heavy = *name == "exact" || n >= 128;
                let steps = if heavy { 100 } else { 200 };
                let (ms, p) = one(gpu, n, *kind, *net, &budget, steps);
                timed[i].push(stats(&ms));
                piped[i].push(p);
            }
        }
        let (clk, pw) = gpu_clock_power();
        let ua = gpu_util(3);
        for (i, (name, _, _)) in kinds.iter().enumerate() {
            let v = format!("n{n}");
            let st = average_rounds(&timed[i]);
            csv.row("step_vs_grid", name, &v, "grid_n", n as f64, "cells");
            csv.stats("step_vs_grid", name, &v, &st);
            let p = mean(&piped[i]);
            csv.row("step_vs_grid", name, &v, "ms_pipelined", p, "ms");
            csv.row("step_vs_grid", name, &v, "fps_pipelined", 1000.0 / p, "1/s");
            csv.row("step_vs_grid", name, &v, "rounds", rounds as f64, "");
            csv.row("step_vs_grid", name, &v, "gpu_clock_end", clk, "MHz");
            csv.util("step_vs_grid", name, &v, ub, ua);
            if *name == "multigrid_2x_v22" {
                csv.row("fps_vs_grid", "sim", &v, "grid_n", n as f64, "cells");
                csv.row("fps_vs_grid", "sim", &v, "ms_median", p, "ms");
            }
            eprintln!("{name:18} n{n:3} gpu {:7.3} ms (min {:.3} max {:.3} p95 {:.3})  pipelined {:7.3} ms = {:6.0} fps  [util {ub:.0}%{} clk {clk:.0} MHz {pw:.0} W]", st.median, st.min, st.max, st.p95, p, 1000.0 / p, if ok { "" } else { " BUSY" });
        }
        csv.save();
    }
}
