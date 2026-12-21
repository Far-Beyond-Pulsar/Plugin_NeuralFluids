//! The showcase scenes (gas, `nf_showcase`) and the liquid hero scenes (`nf_liquid::hero`): sim ms per step of the recorded
//! trajectory (warm-up, then every recorded step timed with GPU timestamps), grid, particle count, steps, for the asset manifest.
use crate::*;
use nf_liquid::hero;
use nf_showcase::scenes;
use std::sync::Arc;

pub fn run(gpu: &Arc<Gpu>) {
    let mut csv = Csv::new("scenes", gpu);
    csv.comment("scene_sim: the recorded trajectory of each showcase / hero scene, every recorded step timed with GPU timestamps (one step per submit), after the scene's own warm-up. gas: Faithful preset (multigrid 2xV(2,2)), grid in cells, the CFL-limited sub-steps counted in substeps_mean. liquid: particles = alive particles at the end, steps = frames x steps per frame, each step = 3 sub-steps.\nNo rounds (a recording is one trajectory); the scenes are the ones whose frames are in docs/images/anim.");
    let (ub, _) = quiet(gpu, "scenes gas");
    for name in scenes::NAMES {
        let mut show = scenes::build(gpu, name, 128).unwrap();
        let mut gstep = 0u32;
        for _ in 0..show.warm_steps {
            if let Some(h) = show.hook.as_mut() {
                h(&mut show.fluid, gstep);
            }
            show.fluid.step(show.dt);
            gstep += 1;
        }
        gpu.sync();
        let steps = show.frames * show.steps_per_frame;
        let mut ms = vec![];
        let mut sub = 0.0;
        for _ in 0..steps {
            if let Some(h) = show.hook.as_mut() {
                h(&mut show.fluid, gstep);
            }
            ms.push(show.fluid.step_timed(show.dt).total_ms);
            sub += show.fluid.last_substeps as f64;
            gstep += 1;
        }
        let st = stats(&ms);
        let d = show.fluid.cfg.dims;
        csv.stats("scene_sim", name, "recording", &st);
        csv.row("scene_sim", name, "recording", "ms_mean", mean(&ms), "ms");
        csv.row("scene_sim", name, "recording", "cells", d[0] as f64 * d[1] as f64 * d[2] as f64, "");
        for (k, v) in ["nx", "ny", "nz"].iter().zip(d) {
            csv.row("scene_sim", name, "recording", k, v as f64, "cells");
        }
        csv.row("scene_sim", name, "recording", "steps", steps as f64, "");
        csv.row("scene_sim", name, "recording", "warm_steps", show.warm_steps as f64, "");
        csv.row("scene_sim", name, "recording", "frames", show.frames as f64, "");
        csv.row("scene_sim", name, "recording", "dt", show.dt as f64, "s");
        csv.row("scene_sim", name, "recording", "substeps_mean", sub / steps as f64, "");
        csv.util("scene_sim", name, "recording", ub, 0.0);
        eprintln!("{name:16} {d:?}: {steps} steps (+{} warm-up), {:.3} ms/step median (mean {:.3}, min {:.3}, max {:.3})", show.warm_steps, st.median, mean(&ms), st.min, st.max);
    }
    csv.save();
    let (ub, _) = quiet(gpu, "scenes liquid");
    for name in hero::names() {
        let mut sc = hero::build(gpu, name, 1.0);
        let steps = sc.info.frames * sc.info.steps_per_frame;
        gpu.sync();
        let mut ms = vec![];
        for _ in 0..steps {
            ms.push(sc.step_timed());
        }
        let st = stats(&ms);
        let d = sc.sys.cfg.dims;
        let parts = sc.sys.alive_count();
        csv.stats("scene_sim", name, "recording", &st);
        csv.row("scene_sim", name, "recording", "ms_mean", mean(&ms), "ms");
        csv.row("scene_sim", name, "recording", "cells", d[0] as f64 * d[1] as f64 * d[2] as f64, "");
        for (k, v) in ["nx", "ny", "nz"].iter().zip(d) {
            csv.row("scene_sim", name, "recording", k, v as f64, "cells");
        }
        csv.row("scene_sim", name, "recording", "particles", parts as f64, "");
        csv.row("scene_sim", name, "recording", "particle_slots", sc.sys.particle_slots() as f64, "");
        csv.row("scene_sim", name, "recording", "steps", steps as f64, "");
        csv.row("scene_sim", name, "recording", "frames", sc.info.frames as f64, "");
        csv.row("scene_sim", name, "recording", "dt", sc.info.dt as f64, "s");
        csv.row("scene_sim", name, "recording", "dx", sc.sys.cfg.dx as f64, "m");
        csv.util("scene_sim", name, "recording", ub, 0.0);
        eprintln!("{name:24} {d:?}: {parts} particles, {steps} steps, {:.3} ms/step median (mean {:.3}, min {:.3}, max {:.3})", st.median, mean(&ms), st.min, st.max);
    }
    csv.save();
}
