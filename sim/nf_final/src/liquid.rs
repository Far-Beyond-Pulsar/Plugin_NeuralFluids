//! (7) Liquid: sub-step ms vs particle count (0.25 M .. 4 M) with stage breakdown, at the liquid presets.
use crate::*;
use nf_liquid::*;
use std::sync::Arc;

const DT: f32 = 1.0 / 60.0;
const FILL: f64 = 0.27; // the dam seeds 45 % x 60 % of the tank

struct Res {
    step_ms: Vec<f64>,
    substeps: f64,
    particles: usize,
    stages: StageTimes,
    ppc: u32,
    cells: u64,
}

fn run_one(gpu: &Arc<Gpu>, level: LiquidQuality, target: usize, steps: usize) -> Res {
    let preset = LiquidPreset::of(level);
    let cells = target as f64 / (FILL * preset.particles_per_cell as f64);
    let k = (((cells / 2.0).cbrt() / 8.0).round() as u32).max(1) * 8;
    let dims = [2 * k, k, k];
    let dx = 1.0 / k as f32; // a 2 m x 1 m x 1 m tank
    let ncells = dims[0] as u64 * dims[1] as u64 * dims[2] as u64;
    let mut c = LiquidConfig::new(dims, dx);
    c.capacity = ((ncells as f64 * preset.particles_per_cell as f64 * FILL * 1.25) as u64).min(u32::MAX as u64 / 2) as u32;
    c = c.with_quality(level);
    let mut s = LiquidSystem::new(gpu, c);
    let d = s.cfg.domain();
    s.seed_box([0.0; 3], [d[0] * 0.45, d[1] * 0.6, d[2]], 0, [0.0; 3]);
    // the dam collapses: the warm-up lets the flow develop (and the clocks ramp)
    for _ in 0..40 {
        s.step(DT);
    }
    gpu.sync();
    let mut ms = vec![];
    let mut sub = 0.0;
    for _ in 0..steps {
        ms.push(s.step_timed(DT));
        sub += s.last_substeps as f64;
    }
    let substeps = sub / steps as f64;
    let stages = s.time_stages_gpu(DT / substeps.round().max(1.0) as f32, 30);
    Res { step_ms: ms, substeps, particles: s.alive_count(), stages, ppc: preset.particles_per_cell, cells: ncells }
}

pub fn run(gpu: &Arc<Gpu>) {
    let mut csv = Csv::new("liquid_substep", gpu);
    csv.comment("liquid_substep: dam break (45 % x 60 % of a 2 x 1 x 1 m tank, 40 warm-up steps of 1/60 s), the four named liquid presets (LiquidPreset::of); ms_step = GPU ms of one step(1/60 s) from timestamps (one step per submit), ms_median = per SUB-step = step / mean sub-steps used (Adaptive in Max). particles = alive particles; the grid is sized so each preset hits the target counts within about +-15 % (multiples of 8 cells).\nliquid_stages: GPU ms of each stage of one sub-step (LiquidSystem::time_stages_gpu: each stage its own submit, median of 30), at about 1 M particles; viscosity stays 0 here (water: the stage does not run).\n2 rounds alternating presets, averaged; 100 timed steps (>= 100 for heavy ones).");
    let levels = [LiquidQuality::Fastest, LiquidQuality::Balanced, LiquidQuality::Faithful, LiquidQuality::Max];
    for target in [250_000usize, 500_000, 1_000_000, 2_000_000, 4_000_000] {
        let (ub, _) = quiet(gpu, &format!("liquid {target}"));
        let mut rs: Vec<Vec<Res>> = levels.iter().map(|_| vec![]).collect();
        for _ in 0..2 {
            for (i, l) in levels.iter().enumerate() {
                rs[i].push(run_one(gpu, *l, target, 100));
            }
        }
        let ua = gpu_util(3);
        for (i, l) in levels.iter().enumerate() {
            let r = &rs[i];
            let st = average_rounds(&r.iter().map(|x| stats(&x.step_ms)).collect::<Vec<_>>());
            let sub = mean(&r.iter().map(|x| x.substeps).collect::<Vec<_>>());
            let parts = r.last().unwrap().particles;
            let (scene, var) = (l.name(), format!("p{parts}"));
            csv.row("liquid_substep", scene, &var, "particles", parts as f64, "");
            csv.row("liquid_substep", scene, &var, "ms_median", st.median / sub, "ms per sub-step");
            csv.row("liquid_substep", scene, &var, "ms_min", st.min / sub, "ms per sub-step");
            csv.row("liquid_substep", scene, &var, "ms_max", st.max / sub, "ms per sub-step");
            csv.row("liquid_substep", scene, &var, "ms_p95", st.p95 / sub, "ms per sub-step");
            csv.row("liquid_substep", scene, &var, "ms_step_median", st.median, "ms per step (1/60 s)");
            csv.row("liquid_substep", scene, &var, "ms_step_min", st.min, "ms per step");
            csv.row("liquid_substep", scene, &var, "ms_step_max", st.max, "ms per step");
            csv.row("liquid_substep", scene, &var, "ms_step_p95", st.p95, "ms per step");
            csv.row("liquid_substep", scene, &var, "substeps_mean", sub, "");
            csv.row("liquid_substep", scene, &var, "particles_per_cell", r.last().unwrap().ppc as f64, "");
            csv.row("liquid_substep", scene, &var, "cells", r.last().unwrap().cells as f64, "");
            csv.row("liquid_substep", scene, &var, "samples", st.n as f64, "steps");
            csv.util("liquid_substep", scene, &var, ub, ua);
            let g = |f: fn(&StageTimes) -> f64| mean(&r.iter().map(|x| f(&x.stages)).collect::<Vec<_>>());
            let stg = [("p2g", g(|t| t.p2g_ms)), ("grid", g(|t| t.grid_ms)), ("viscosity", g(|t| t.viscosity_ms)), ("projection", g(|t| t.project_ms)), ("g2p", g(|t| t.g2p_ms))];
            for (sn, v) in stg {
                csv.row("liquid_stage_all", scene, &format!("{sn}_p{parts}"), "ms_median", v, "ms per sub-step");
                csv.row("liquid_stage_all", scene, &format!("{sn}_p{parts}"), "particles", parts as f64, "");
                if target == 1_000_000 {
                    csv.row("liquid_stages", scene, sn, "ms_median", v, "ms per sub-step");
                }
            }
            eprintln!("{:9} {parts:8} particles: sub-step {:7.3} ms (step {:7.3} ms, {:.2} sub-steps; min {:.3} max {:.3} p95 {:.3})  stages p2g {:.2} grid {:.2} proj {:.2} g2p {:.2}", l.name(), st.median / sub, st.median, sub, st.min, st.max, st.p95, stg[0].1, stg[1].1, stg[3].1, stg[4].1);
        }
        csv.save();
    }
}
