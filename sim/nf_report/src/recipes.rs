//! Named chart recipes. Each reads one bench from the long-format dataset (SCHEMA.md) and returns
//! SVG, or `None` when the dataset lacks that bench.

use crate::bar::*;
use crate::data::*;
use crate::heatmap::*;
use crate::line::*;
use crate::pareto::*;
use crate::theme::Theme;

pub type Recipe = fn(&Dataset, &Theme) -> Option<String>;

pub const RECIPES: &[(&str, Recipe)] = &[
    ("step_vs_grid", step_vs_grid),
    ("stage_breakdown", stage_breakdown),
    ("projection_pareto", projection_pareto),
    ("fps_vs_grid", fps_vs_grid),
    ("frame_time_stacked", frame_time_stacked),
    ("liquid_substep", liquid_substep),
    ("upscaler_pareto", upscaler_pareto),
    ("mg_convergence", mg_convergence),
    ("dambreak_front", dambreak_front),
    ("step_heatmap", step_heatmap),
    ("step_fps_vs_grid", crate::recipes_final::step_fps_vs_grid),
    ("stage_breakdown_64", crate::recipes_final::stage_breakdown_64),
    ("projection_pareto_128", crate::recipes_final::projection_pareto_128),
    ("projection_pareto_div", crate::recipes_final::projection_pareto_div),
    ("projection_pareto_div_128", crate::recipes_final::projection_pareto_div_128),
    ("quality_presets", crate::recipes_final::quality_presets),
    ("quality_presets_div", crate::recipes_final::quality_presets_div),
    ("quality_options", crate::recipes_final::quality_options),
    ("render_cost", crate::recipes_final::render_cost),
    ("liquid_render", crate::recipes_final::liquid_render),
    ("liquid_stages", crate::recipes_final::liquid_stages),
    ("frame_rate_model", crate::recipes_final::frame_rate_model),
    ("upscaler_pareto_nowind", crate::recipes_final::upscaler_pareto_nowind),
];

/// `rbgs` -> `RBGS`, `multigrid` -> `Multigrid`, `water_honey` -> `Water honey`.
pub fn pretty(s: &str) -> String {
    match s {
        "rbgs" => "RBGS".into(),
        "mg" => "Multigrid".into(),
        "cg" => "CG".into(),
        "fmg" => "Full multigrid".into(),
        "vcycle" => "V-cycle".into(),
        "wcycle" => "W-cycle".into(),
        "fsr" => "FSR-style".into(),
        "multigrid_1x_v22" => "Multigrid 1\u{d7}V(2,2)".into(),
        "multigrid_2x_v22" => "Multigrid 2\u{d7}V(2,2)".into(),
        "multigrid_v22" => "Multigrid V(2,2)".into(),
        "multigrid_v11" => "Multigrid V(1,1)".into(),
        "multigrid_w22" => "Multigrid W(2,2)".into(),
        "neural_2_rbgs" => "Neural + 2 RBGS".into(),
        "neural_mg" => "Neural + multigrid".into(),
        "neural_large" => "Large net + RBGS".into(),
        "exact" => "Exact (PCG)".into(),
        _ => {
            let t = s.replace('_', " ");
            let mut c = t.chars();
            c.next().map(|f| f.to_uppercase().collect::<String>() + c.as_str()).unwrap_or_default()
        }
    }
}

/// (scene, records sorted by metric `x`) per scene, scene order of appearance.
pub(crate) fn by_scene(ds: &Dataset, bench: &str, x: &str, y: &str) -> Vec<(String, Vec<Record>)> {
    let recs: Vec<Record> = ds.records(bench).into_iter().filter(|r| r.get(x).is_some() && r.get(y).is_some()).collect();
    Dataset::scenes(&recs)
        .into_iter()
        .map(|s| {
            let mut v: Vec<Record> = recs.iter().filter(|r| r.scene == s).cloned().collect();
            v.sort_by(|a, b| a.get(x).partial_cmp(&b.get(x)).unwrap());
            (s, v)
        })
        .collect()
}

pub(crate) fn xs_of(groups: &[(String, Vec<Record>)], x: &str) -> Vec<f64> {
    let mut v: Vec<f64> = groups.iter().flat_map(|g| g.1.iter().filter_map(|r| r.get(x))).collect();
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v.dedup();
    v
}

pub(crate) fn unit_of(ds: &Dataset, bench: &str, metric: &str, default: &str) -> String {
    ds.rows.iter().find(|r| r.bench == bench && r.metric == metric && !r.unit.is_empty()).map(|r| r.unit.clone()).unwrap_or(default.into())
}

pub fn step_vs_grid(ds: &Dataset, th: &Theme) -> Option<String> {
    let g = by_scene(ds, "step_vs_grid", "grid_n", "ms_median");
    if g.is_empty() {
        return None;
    }
    let series = g
        .iter()
        .map(|(name, recs)| Series {
            name: pretty(name),
            points: recs.iter().map(|r| (r.get("grid_n").unwrap(), r.get("ms_median").unwrap())).collect(),
            band: if recs.iter().all(|r| r.get("ms_min").is_some() && r.get("ms_max").is_some()) {
                Some(recs.iter().map(|r| (r.get("ms_min").unwrap(), r.get("ms_max").unwrap())).collect())
            } else {
                None
            },
            markers: true,
            ..Default::default()
        })
        .collect();
    Some(
        LineChart {
            title: "Step time vs grid size".into(),
            subtitle: "Median GPU time of one fluid step, plume with sphere; band is min to max; Jacobi 8, RBGS 16, Neural + 2 RBGS".into(),
            x_label: "Grid size N (N\u{b3} cells)".into(),
            y_label: "Step time (ms, lower is better)".into(),
            log_x: true,
            log_y: true,
            x_ticks: Some(xs_of(&g, "grid_n")),
            series,
            ref_lines: vec![
                RefLine { value: 1.0, label: "1 ms (1000 fps)".into() },
                RefLine { value: 4.0, label: "4 ms".into() },
                RefLine { value: 16.7, label: "16.7 ms".into() },
            ],
            ..Default::default()
        }
        .to_svg(th),
    )
}

pub fn stage_breakdown(ds: &Dataset, th: &Theme) -> Option<String> {
    let recs: Vec<Record> = ds.records("stage_breakdown").into_iter().filter(|r| r.get("ms_median").is_some()).collect();
    if recs.is_empty() {
        return None;
    }
    let cats = Dataset::scenes(&recs);
    let mut stages: Vec<String> = vec![];
    for r in &recs {
        if !stages.contains(&r.variant) {
            stages.push(r.variant.clone());
        }
    }
    let series = stages
        .iter()
        .map(|s| BarSeries {
            name: pretty(s),
            values: cats.iter().map(|c| recs.iter().find(|r| &r.scene == c && &r.variant == s).and_then(|r| r.get("ms_median")).unwrap_or(f64::NAN)).collect(),
        })
        .collect();
    Some(
        BarChart {
            title: "Where a step's time goes at 128\u{b3}".into(),
            subtitle: "Median GPU time per stage in ms, stacked; total above each bar; plume with sphere".into(),
            y_label: "Step time (ms, lower is better)".into(),
            x_label: "Pressure projection".into(),
            categories: cats.iter().map(|c| pretty(c)).collect(),
            series,
            stacked: true,
            ..Default::default()
        }
        .to_svg(th),
    )
}

pub(crate) fn pareto(ds: &Dataset, th: &Theme, bench: &str, y: &str, title: &str, subtitle: &str, ylabel: &str) -> Option<String> {
    let recs: Vec<Record> = ds.records(bench).into_iter().filter(|r| r.get("ms_median").is_some() && r.get(y).is_some()).collect();
    if recs.is_empty() {
        return None;
    }
    let groups = Dataset::scenes(&recs);
    let mut points: Vec<ParetoPoint> = recs
        .iter()
        .map(|r| ParetoPoint { label: r.variant.replace('_', " "), group: groups.iter().position(|g| *g == r.scene).unwrap(), x: r.get("ms_median").unwrap(), y: r.get(y).unwrap() })
        .collect();
    // many points: only the Pareto frontier and each family's best point keep a label, the rest stay as dots
    if points.len() > 14 {
        let xy: Vec<(f64, f64)> = points.iter().map(|p| (p.x, p.y)).collect();
        let keep: Vec<usize> = crate::pareto::frontier_indices(&xy);
        let mut best: Vec<usize> = vec![];
        for g in 0..groups.len() {
            if let Some(i) = (0..points.len()).filter(|&i| points[i].group == g).min_by(|&a, &b| points[a].y.partial_cmp(&points[b].y).unwrap()) {
                best.push(i);
            }
        }
        for (i, p) in points.iter_mut().enumerate() {
            if !keep.contains(&i) && !best.contains(&i) {
                p.label.clear();
            }
        }
    }
    Some(
        ParetoScatter {
            title: title.into(),
            subtitle: subtitle.into(),
            x_label: "GPU time (ms, log scale)".into(),
            y_label: ylabel.into(),
            groups: groups.iter().map(|g| pretty(g)).collect(),
            points,
            ..Default::default()
        }
        .to_svg(th),
    )
}

pub fn projection_pareto(ds: &Dataset, th: &Theme) -> Option<String> {
    pareto(
        ds,
        th,
        "projection_pareto",
        "residual_rel",
        "Projection accuracy vs cost at 64\u{b3}",
        "Closed loop on real solver states (4 scenes, geometric mean); dashed line is the Pareto frontier",
        "Relative L2 residual |Aq - D| / |D| (log scale)",
    )
}

pub fn upscaler_pareto(ds: &Dataset, th: &Theme) -> Option<String> {
    pareto(
        ds,
        th,
        "upscaler_pareto",
        "error",
        "Upscaler error vs cost",
        "L1 error against the fine field relative to cubic interpolation (1.0), all held-out frames; dashed line is the Pareto frontier",
        "L1 error relative to cubic + conservation (log scale)",
    )
}

pub(crate) fn ms_by(ds: &Dataset, bench: &str, scene: &str) -> Vec<(f64, f64)> {
    let mut v: Vec<(f64, f64)> = ds.records(bench).into_iter().filter(|r| r.scene == scene).filter_map(|r| Some((r.get("grid_n")?, r.get("ms_median")?))).collect();
    v.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
    v
}

pub fn fps_vs_grid(ds: &Dataset, th: &Theme) -> Option<String> {
    let sim = ms_by(ds, "fps_vs_grid", "sim");
    let ren = ms_by(ds, "fps_vs_grid", "render");
    if sim.is_empty() {
        return None;
    }
    let fps = |v: &[(f64, f64)]| v.iter().map(|&(n, ms)| (n, 1000.0 / ms)).collect::<Vec<_>>();
    let mut series = vec![Series { name: "Simulation".into(), points: fps(&sim), markers: true, ..Default::default() }];
    if !ren.is_empty() {
        series.push(Series { name: "Render".into(), points: fps(&ren), markers: true, ..Default::default() });
        let both: Vec<(f64, f64)> = sim.iter().filter_map(|&(n, a)| ren.iter().find(|r| r.0 == n).map(|r| (n, a + r.1))).collect();
        series.push(Series { name: "Sim + render".into(), points: fps(&both), markers: true, color: Some(3), ..Default::default() });
    }
    let ticks: Vec<f64> = sim.iter().map(|p| p.0).collect();
    Some(
        LineChart {
            title: "Frame rate vs grid size".into(),
            subtitle: "Frames per second from median GPU time; Sim + render adds the two times".into(),
            x_label: "Grid size N (N\u{b3} cells)".into(),
            y_label: "Frames per second (higher is better)".into(),
            log_x: true,
            log_y: true,
            x_ticks: Some(ticks),
            series,
            ref_lines: vec![
                RefLine { value: 1000.0, label: "1,000 fps (1 ms)".into() },
                RefLine { value: 500.0, label: "500 fps (2 ms)".into() },
                RefLine { value: 250.0, label: "250 fps (4 ms)".into() },
                RefLine { value: 60.0, label: "60 fps (16.7 ms)".into() },
            ],
            ..Default::default()
        }
        .to_svg(th),
    )
}

pub fn frame_time_stacked(ds: &Dataset, th: &Theme) -> Option<String> {
    let sim = ms_by(ds, "fps_vs_grid", "sim");
    let ren = ms_by(ds, "fps_vs_grid", "render");
    if sim.is_empty() || ren.is_empty() {
        return None;
    }
    let ns: Vec<f64> = sim.iter().map(|p| p.0).filter(|n| ren.iter().any(|r| r.0 == *n)).collect();
    let get = |v: &[(f64, f64)], n: f64| v.iter().find(|p| p.0 == n).map(|p| p.1).unwrap_or(f64::NAN);
    Some(
        BarChart {
            title: "Frame time: simulation and render".into(),
            subtitle: "Median GPU ms per frame, stacked; total above each bar".into(),
            x_label: "Grid size N (N\u{b3} cells)".into(),
            y_label: "Frame time (ms, lower is better)".into(),
            categories: ns.iter().map(|n| format!("{n:.0}")).collect(),
            series: vec![
                BarSeries { name: "Simulation".into(), values: ns.iter().map(|&n| get(&sim, n)).collect() },
                BarSeries { name: "Render".into(), values: ns.iter().map(|&n| get(&ren, n)).collect() },
            ],
            stacked: true,
            ..Default::default()
        }
        .to_svg(th),
    )
}

pub fn liquid_substep(ds: &Dataset, th: &Theme) -> Option<String> {
    let g = by_scene(ds, "liquid_substep", "particles", "ms_median");
    if g.is_empty() {
        return None;
    }
    let series = g
        .iter()
        .map(|(name, recs)| Series {
            name: pretty(name),
            points: recs.iter().map(|r| (r.get("particles").unwrap(), r.get("ms_median").unwrap())).collect(),
            markers: true,
            ..Default::default()
        })
        .collect();
    Some(
        LineChart {
            title: "Liquid substep time vs particle count".into(),
            subtitle: "Median GPU time of one FLIP substep".into(),
            x_label: "Particles".into(),
            y_label: "Substep time (ms, lower is better)".into(),
            log_x: true,
            log_y: true,
            series,
            ref_lines: vec![RefLine { value: 1.0, label: "1 ms".into() }, RefLine { value: 4.0, label: "4 ms".into() }],
            ..Default::default()
        }
        .to_svg(th),
    )
}

pub fn mg_convergence(ds: &Dataset, th: &Theme) -> Option<String> {
    let g = by_scene(ds, "mg_convergence", "cycle", "residual_rel");
    if g.is_empty() {
        return None;
    }
    let series = g
        .iter()
        .map(|(name, recs)| Series {
            name: pretty(name),
            points: recs.iter().map(|r| (r.get("cycle").unwrap(), r.get("residual_rel").unwrap())).collect(),
            markers: true,
            ..Default::default()
        })
        .collect();
    Some(
        LineChart {
            title: "Multigrid convergence".into(),
            subtitle: "Relative residual after each cycle".into(),
            x_label: "Cycle".into(),
            y_label: "Relative residual (log scale, lower is better)".into(),
            log_y: true,
            series,
            ..Default::default()
        }
        .to_svg(th),
    )
}

pub fn dambreak_front(ds: &Dataset, th: &Theme) -> Option<String> {
    let g = by_scene(ds, "dambreak_front", "t", "x_front");
    if g.is_empty() {
        return None;
    }
    let mut series: Vec<Series> = vec![];
    let mut next = 0;
    for (name, recs) in &g {
        let analytic = name.contains("analytic");
        let s = Series {
            name: if analytic { "Analytic".into() } else { pretty(name) },
            points: recs.iter().map(|r| (r.get("t").unwrap(), r.get("x_front").unwrap())).collect(),
            markers: !analytic,
            dashed: analytic,
            color: Some(if analytic { 6 } else { next }),
            ..Default::default()
        };
        if !analytic {
            next += 1;
        }
        series.push(s);
    }
    Some(
        LineChart {
            title: "Dam break: front position".into(),
            subtitle: "Simulated front against the analytic shallow-water solution".into(),
            x_label: format!("Time (s)"),
            y_label: format!("Front position x ({})", unit_of(ds, "dambreak_front", "x_front", "m")),
            series,
            ..Default::default()
        }
        .to_svg(th),
    )
}

pub fn step_heatmap(ds: &Dataset, th: &Theme) -> Option<String> {
    let g = by_scene(ds, "step_vs_grid", "grid_n", "ms_median");
    if g.is_empty() {
        return None;
    }
    let cols = xs_of(&g, "grid_n");
    Some(
        Heatmap {
            title: "Step time by projection and grid size".into(),
            subtitle: "Median GPU ms per step".into(),
            x_label: "Grid size N (N\u{b3} cells)".into(),
            cols: cols.iter().map(|n| format!("{n:.0}")).collect(),
            rows: g.iter().map(|(n, _)| pretty(n)).collect(),
            values: g.iter().map(|(_, recs)| cols.iter().map(|c| recs.iter().find(|r| r.get("grid_n") == Some(*c)).and_then(|r| r.get("ms_median"))).collect()).collect(),
            log_color: true,
            unit: "ms".into(),
            height: 180.0 + 54.0 * g.len() as f64,
            ..Default::default()
        }
        .to_svg(th),
    )
}
