//! Synthetic benchmark data in the long format, used to test the charts end to end.
//! The numbers are made up (deterministic formulas), not measurements.

use crate::data::Dataset;

fn jitter(seed: u64) -> f64 {
    let mut x = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    x ^= x >> 29;
    ((x % 2000) as f64 / 1000.0) - 1.0
}

pub fn demo_dataset() -> Dataset {
    let mut d = Dataset::default();
    let grids: [f64; 7] = [32.0, 48.0, 64.0, 96.0, 128.0, 192.0, 256.0];

    // step_vs_grid: ms ~ c * N^3
    for (k, (kind, c)) in [("jacobi", 4.2e-6), ("rbgs", 2.4e-6), ("multigrid", 1.1e-6), ("neural", 0.62e-6)].iter().enumerate() {
        for (g, n) in grids.iter().enumerate() {
            let ms = 0.05 + c * n.powi(3) * (1.0 + 0.02 * jitter((k * 10 + g) as u64));
            let v = format!("n{}", *n as u32);
            d.push("step_vs_grid", kind, &v, "grid_n", *n, "cells");
            d.push("step_vs_grid", kind, &v, "ms_median", ms, "ms");
            d.push("step_vs_grid", kind, &v, "ms_min", ms * 0.93, "ms");
            d.push("step_vs_grid", kind, &v, "ms_max", ms * 1.12, "ms");
        }
    }
    // stage_breakdown at 128^3
    let stages = ["advect", "forces", "project", "advect_scalars", "boundary"];
    let proj = [("jacobi", 8.8), ("rbgs", 5.0), ("multigrid", 2.3), ("neural", 1.3)];
    for (kind, p) in proj {
        let vals = [0.55, 0.12, p, 0.30, 0.08];
        for (s, v) in stages.iter().zip(vals) {
            d.push("stage_breakdown", kind, s, "ms_median", v, "ms");
        }
    }
    // projection_pareto: residual vs ms
    let pp: [(&str, Vec<(&str, f64, f64)>); 4] = [
        ("jacobi", vec![("20 iters", 0.9, 0.5), ("40 iters", 1.8, 0.28), ("80 iters", 3.6, 0.1), ("160 iters", 7.2, 0.02), ("320 iters", 14.4, 1.2e-3)]),
        ("rbgs", vec![("10 iters", 0.6, 0.45), ("20 iters", 1.2, 0.15), ("40 iters", 2.4, 0.02), ("80 iters", 4.8, 6e-4), ("160 iters", 9.6, 5e-7)]),
        ("multigrid", vec![("1 cycle", 0.4, 0.08), ("2 cycles", 0.8, 8e-3), ("3 cycles", 1.2, 8e-4), ("4 cycles", 1.6, 9e-5), ("6 cycles", 2.4, 1e-6)]),
        ("neural", vec![("net only", 0.35, 0.06), ("+1 sweep", 0.45, 0.03), ("+2 sweeps", 0.55, 0.012), ("+4 sweeps", 0.75, 2.5e-3)]),
    ];
    for (kind, pts) in pp {
        for (lab, ms, r) in pts {
            d.push("projection_pareto", kind, lab, "ms_median", ms, "ms");
            d.push("projection_pareto", kind, lab, "residual_rel", r, "");
        }
    }
    // fps_vs_grid
    for (g, n) in grids.iter().enumerate() {
        let v = format!("n{}", *n as u32);
        d.push("fps_vs_grid", "sim", &v, "grid_n", *n, "cells");
        d.push("fps_vs_grid", "sim", &v, "ms_median", 0.04 + 0.3e-6 * n.powi(3) * (1.0 + 0.02 * jitter(g as u64 + 100)), "ms");
        d.push("fps_vs_grid", "render", &v, "grid_n", *n, "cells");
        d.push("fps_vs_grid", "render", &v, "ms_median", 0.25 + 0.12e-6 * n.powi(3), "ms");
    }
    // liquid_substep
    for (scene, c) in [("dam_break", 1.4e-3), ("pour", 1.9e-3)] {
        for (i, p) in [1e4, 2.5e4, 5e4, 1e5, 2.5e5, 5e5, 1e6, 2e6].iter().enumerate() {
            let v = format!("p{}", *p as u64);
            d.push("liquid_substep", scene, &v, "particles", *p, "particles");
            d.push("liquid_substep", scene, &v, "ms_median", 0.08 + c * p / 1000.0 * (1.0 + 0.03 * jitter(i as u64 + 7)), "ms");
        }
    }
    // upscaler_pareto
    let up: [(&str, Vec<(&str, f64, f64)>); 3] = [
        ("bilinear", vec![("x2", 0.04, 0.062), ("x4", 0.04, 0.11)]),
        ("bicubic", vec![("x2", 0.09, 0.041), ("x4", 0.11, 0.083)]),
        ("neural", vec![("x2 small", 0.22, 0.021), ("x2 large", 0.55, 0.014), ("x4 small", 0.30, 0.048), ("x4 large", 0.80, 0.031)]),
    ];
    for (m, pts) in up {
        for (lab, ms, e) in pts {
            d.push("upscaler_pareto", m, lab, "ms_median", ms, "ms");
            d.push("upscaler_pareto", m, lab, "error", e, "rmse");
        }
    }
    // mg_convergence
    for (s, rate) in [("vcycle", 0.11), ("wcycle", 0.06), ("fmg", 0.03)] {
        for c in 0..=8 {
            let v = format!("c{c}");
            d.push("mg_convergence", s, &v, "cycle", c as f64, "");
            d.push("mg_convergence", s, &v, "residual_rel", f64::powi(rate, c) * (1.0 + 0.1 * jitter(c as u64 + 40)).abs(), "");
        }
    }
    // dam break front
    for i in 0..=25 {
        let t = i as f64 * 0.1;
        let v = format!("t{i}");
        let analytic = 2.0 * (9.81f64 * 0.6).sqrt() * t * 0.5 + 0.0;
        d.push("dambreak_front", "analytic", &v, "t", t, "s");
        d.push("dambreak_front", "analytic", &v, "x_front", analytic, "m");
        let lag = if t < 0.3 { 0.5 + t } else { 0.93 };
        d.push("dambreak_front", "flip", &v, "t", t, "s");
        d.push("dambreak_front", "flip", &v, "x_front", analytic * lag.min(0.96) + 0.01 * jitter(i as u64 + 900), "m");
    }
    d
}
