//! (4) Quality presets (Fastest..Max) and the opt-in options one at a time, at 64^3 and 128^3.
use crate::*;
use nf_solver::*;
use std::sync::Arc;

const WARM: usize = 50;
const STEPS: usize = 200;
const DT: f32 = 0.02;

#[derive(Clone)]
struct Variant {
    name: String,
    projection: ProjectionKind,
    quality: QualitySettings,
}

struct Run {
    ms: Vec<f64>,
    species: Vec<[f32; 4]>,
    mass0: f64,
    mass: f64,
    div: f64,
    tiles: Option<(u32, u32)>,
}

fn run_one(gpu: &Arc<Gpu>, scene: &str, n: u32, v: &Variant) -> Run {
    let dims = [n, n, n];
    let mut s = if scene == "rayleigh_taylor" { scenes::rayleigh_taylor(gpu, dims) } else { scenes::smoke_plume(gpu, dims) };
    s.cfg.substeps = Some(1);
    s.set_projection(v.projection);
    s.set_quality(v.quality.clone());
    let dt = if scene == "rayleigh_taylor" { 0.005 } else { DT };
    let mass0 = s.species_totals()[0];
    for _ in 0..WARM {
        s.step(dt);
    }
    gpu.sync();
    let mut ms = Vec::with_capacity(STEPS);
    for _ in 0..STEPS {
        ms.push(s.step_timed(dt).total_ms);
    }
    let mut divs = vec![];
    for _ in 0..5 {
        s.step(dt);
        let r = s.proj.residual(&s.g);
        divs.push((r.max_div_after / r.max_d.max(1e-12)) as f64);
    }
    let tiles = s.active_tiles();
    Run { ms, species: s.read_species(), mass0, mass: s.species_totals()[0], div: pct(&divs, 0.5), tiles }
}

fn emit(csv: &mut Csv, bench: &str, scene: &str, name: &str, n: u32, rounds: &[Run], reference: Option<&Run>, rounds_n: usize, ub: f64, ua: f64) -> (f64, f64) {
    let st = average_rounds(&rounds.iter().map(|r| stats(&r.ms)).collect::<Vec<_>>());
    let last = rounds.last().unwrap();
    let var = format!("{name}_n{n}");
    csv.row(bench, scene, &var, "grid_n", n as f64, "cells");
    csv.stats(bench, scene, &var, &st);
    csv.row(bench, scene, &var, "rounds", rounds_n as f64, "");
    csv.row(bench, scene, &var, "residual_rel", mean(&rounds.iter().map(|r| r.div).collect::<Vec<_>>()), "max div / max D");
    if scene == "rayleigh_taylor" {
        csv.row(bench, scene, &var, "mass_drift", (last.mass - last.mass0) / last.mass0, "relative to the start (closed box)");
    }
    if let Some(rf) = reference {
        let rsum: f64 = rf.species.iter().map(|v| v[0] as f64).sum();
        let err = last.species.iter().zip(&rf.species).map(|(a, b)| (a[0] - b[0]).abs() as f64).sum::<f64>() / rsum.max(1e-12);
        csv.row(bench, scene, &var, "error", err, "species L1 vs faithful");
        csv.row(bench, scene, &var, "mass_vs_faithful", last.mass / rf.mass - 1.0, "total species mass, relative to faithful");
    }
    if let Some((a, t)) = last.tiles {
        csv.row(bench, scene, &var, "active_tile_fraction", a as f64 / t as f64, "");
    }
    csv.util(bench, scene, &var, ub, ua);
    (st.median, st.min)
}

pub fn run(gpu: &Arc<Gpu>) {
    let mut csv = Csv::new("quality", gpu);
    csv.comment("quality_presets: FluidPreset::of(level) on the plume with sphere (open) and Rayleigh-Taylor (closed box, mass_drift); quality_options: one option at a time on top of Faithful (multigrid 2xV(2,2)) on the plume.\n200 timed steps after 50 warm-up (timestamps, one step per submit), 3 rounds alternating the variants, rounds averaged. residual_rel = median of 5 samples of max|div|/max|D| after the projection at the end of the run; error and mass_vs_faithful compare with the Faithful run of the same round (chaotic scenes: a trajectory difference counts as error); mass_drift only for the closed box.");
    let levels = QualityLevel::ALL;
    let preset_variants: Vec<Variant> = levels.iter().map(|l| {
        let p = FluidPreset::of(*l);
        Variant { name: l.name().to_string(), projection: p.projection, quality: p.quality }
    }).collect();
    let faithful = FluidPreset::of(QualityLevel::Faithful);
    let mk = |name: &str, f: &dyn Fn(&mut QualitySettings)| {
        let mut q = faithful.quality.clone();
        f(&mut q);
        Variant { name: name.to_string(), projection: faithful.projection, quality: q }
    };
    let options: Vec<Variant> = vec![
        mk("baseline", &|_| {}),
        mk("cull_default", &|q| q.cull = Some(CullSettings::default())),
        mk("cull_eps_1e-3", &|q| q.cull = Some(CullSettings { species_eps: 1e-3, ..Default::default() })),
        mk("cull_eps_1e-2_speed_ignored", &|q| q.cull = Some(CullSettings { species_eps: 1e-2, speed_eps: 1e9, ..Default::default() })),
        mk("f16_velocity", &|q| q.f16.velocity = true),
        mk("f16_species", &|q| q.f16.species = true),
        mk("f16_both", &|q| q.f16 = F16Reads { velocity: true, species: true }),
        mk("w_cycle_1_level", &|q| q.projection.cycle = CycleKind::W { levels: 1 }),
        mk("w_cycle_2_levels", &|q| q.projection.cycle = CycleKind::W { levels: 2 }),
        mk("early_out_0.03", &|q| q.projection.early_out = Some(0.03)),
        mk("early_out_0.1", &|q| q.projection.early_out = Some(0.1)),
        mk("lag2_no_sweeps", &|q| {
            q.projection.lag = 2;
            q.projection.lag_sweeps = 0;
        }),
        mk("lag2_2_sweeps", &|q| {
            q.projection.lag = 2;
            q.projection.lag_sweeps = 2;
        }),
    ];
    let rounds = 3;
    for n in [64u32, 128] {
        // presets: two scenes
        for scene in ["smoke_plume", "rayleigh_taylor"] {
            let (ub, _) = quiet(gpu, &format!("presets {scene} n{n}"));
            let mut runs: Vec<Vec<Run>> = preset_variants.iter().map(|_| vec![]).collect();
            for _ in 0..rounds {
                for (i, v) in preset_variants.iter().enumerate() {
                    runs[i].push(run_one(gpu, scene, n, v));
                }
            }
            let ua = gpu_util(3);
            let fi = levels.iter().position(|l| *l == QualityLevel::Faithful).unwrap();
            for (i, v) in preset_variants.iter().enumerate() {
                let reference = if i == fi { None } else { runs[fi].last() };
                let (m, mn) = emit(&mut csv, "quality_presets", scene, &v.name, n, &runs[i], reference, rounds, ub, ua);
                eprintln!("{scene:16} n{n:3} {:9} {m:6.3} ms (min {mn:.3}) {:6.0} fps div {:.2e}", v.name, 1000.0 / m, runs[i].last().unwrap().div);
            }
            csv.save();
        }
        // options: plume only
        let (ub, _) = quiet(gpu, &format!("options n{n}"));
        let mut runs: Vec<Vec<Run>> = options.iter().map(|_| vec![]).collect();
        for _ in 0..rounds {
            for (i, v) in options.iter().enumerate() {
                runs[i].push(run_one(gpu, "smoke_plume", n, v));
            }
        }
        let ua = gpu_util(3);
        let base_ms = average_rounds(&runs[0].iter().map(|r| stats(&r.ms)).collect::<Vec<_>>()).median;
        for (i, v) in options.iter().enumerate() {
            let reference = if i == 0 { None } else { runs[0].last() };
            let (m, mn) = emit(&mut csv, "quality_options", "smoke_plume", &v.name, n, &runs[i], reference, rounds, ub, ua);
            csv.row("quality_options", "smoke_plume", &format!("{}_n{n}", v.name), "ms_delta_pct", (m / base_ms - 1.0) * 100.0, "% vs baseline");
            eprintln!("option {:28} n{n:3} {m:6.3} ms (min {mn:.3}) {:+.1} % vs baseline, div {:.2e}", v.name, (m / base_ms - 1.0) * 100.0, runs[i].last().unwrap().div);
        }
        csv.save();
    }
}
