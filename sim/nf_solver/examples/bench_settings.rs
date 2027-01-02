//! Every quality level on the plume, Rayleigh-Taylor and pillars scenes at 64^3 and 128^3, plus the liquid levels:
//! `cargo run -p nf_solver --release --example bench_settings` writes `sim/out/bench/settings.csv`
//! (`bench,scene,variant,metric,value,unit`, see `nf_report/SCHEMA.md`).
//! Each variant is timed in `ROUNDS` alternating rounds (GPU timestamps, `step_timed`); the round with the lowest
//! median is kept, because other work on the GPU only ever adds time. Run it alone.

#![expect(clippy::disallowed_methods)]

use nf_core::Gpu;
use nf_solver::*;
use std::fmt::Write;

const WARM: usize = 30;
const STEPS: usize = 100;
const ROUNDS: usize = 5;
const DT: f32 = 0.02;

struct Run {
    ms: Vec<f64>,
    species: Vec<[f32; 4]>,
    mass0: f64,
    mass: f64,
    div: f64,
}

fn run(gpu: &std::sync::Arc<Gpu>, scene: &str, n: u32, p: &FluidPreset) -> Run {
    let dims = [n, n, n];
    let mut s = match scene {
        "smoke_plume" => scenes::smoke_plume(gpu, dims),
        "rayleigh_taylor" => scenes::rayleigh_taylor(gpu, dims),
        _ => scenes::pillars(gpu, dims),
    };
    s.cfg.substeps = Some(1);
    s.set_projection(p.projection);
    s.set_quality(p.quality.clone());
    let mass0 = s.species_totals()[0];
    let mut ms = vec![];
    for i in 0..WARM + STEPS {
        let t = s.step_timed(DT);
        if i >= WARM {
            ms.push(t.total_ms);
        }
    }
    let r = s.proj.residual(&s.g);
    Run {
        ms,
        species: s.read_species(),
        mass0,
        mass: s.species_totals()[0],
        div: (r.max_div_after / r.max_d.max(1e-12)) as f64,
    }
}

fn median(v: &[f64]) -> f64 {
    let mut v = v.to_vec();
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

fn main() {
    let gpu = Gpu::new().expect("gpu");
    let mut csv = String::from("bench,scene,variant,metric,value,unit\n");
    println!(
        "adapter {} (check nvidia-smi: other GPU work adds noise)",
        gpu.adapter_name
    );
    for scene in ["smoke_plume", "rayleigh_taylor", "pillars"] {
        for n in [64u32, 128] {
            let levels = QualityLevel::ALL;
            let mut best: Vec<Option<Run>> = levels.iter().map(|_| None).collect();
            for _ in 0..ROUNDS {
                for (i, l) in levels.iter().enumerate() {
                    let r = run(&gpu, scene, n, &FluidPreset::of(*l));
                    if best[i]
                        .as_ref()
                        .is_none_or(|b| median(&r.ms) < median(&b.ms))
                    {
                        best[i] = Some(r);
                    }
                }
            }
            let fi = levels
                .iter()
                .position(|l| *l == QualityLevel::Faithful)
                .unwrap();
            let reference = best[fi].as_ref().unwrap();
            let rsum: f64 = reference.species.iter().map(|v| v[0] as f64).sum();
            for (i, l) in levels.iter().enumerate() {
                let r = best[i].as_ref().unwrap();
                let (med, mn, mx) = (
                    median(&r.ms),
                    r.ms.iter().cloned().fold(f64::MAX, f64::min),
                    r.ms.iter().cloned().fold(0.0, f64::max),
                );
                let err = r
                    .species
                    .iter()
                    .zip(&reference.species)
                    .map(|(a, b)| (a[0] - b[0]).abs() as f64)
                    .sum::<f64>()
                    / rsum.max(1e-12);
                let var = format!("{}_n{n}", l.name());
                let mut row = |m: &str, v: f64, u: &str| {
                    writeln!(csv, "settings,{scene},{var},{m},{v},{u}").unwrap();
                };
                row("grid_n", n as f64, "cells");
                row("ms_median", med, "ms");
                row("ms_min", mn, "ms");
                row("ms_max", mx, "ms");
                row("fps", 1000.0 / med, "1/s");
                row("residual_rel", r.div, "max div / max D");
                if scene == "rayleigh_taylor" {
                    row(
                        "mass_drift",
                        (r.mass - r.mass0) / r.mass0,
                        "relative to the start (closed box)",
                    );
                }
                row(
                    "mass_vs_faithful",
                    r.mass / reference.mass - 1.0,
                    "total species mass, relative to faithful",
                );
                row("error", err, "species L1 vs faithful");
                println!("{scene:16} n{n:3} {:9} {med:6.3} ms (min {mn:.3}, max {mx:.3}) {:7.0} fps  div {:.2e}  mass vs faithful {:+.2e}  err vs faithful {err:.3e}", l.name(), 1000.0 / med, r.div, r.mass / reference.mass - 1.0);
            }
        }
    }
    std::fs::create_dir_all("sim/out/bench").ok();
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../out/bench/settings.csv");
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    std::fs::write(&path, csv).unwrap();
    println!("wrote {}", path.display());
}
