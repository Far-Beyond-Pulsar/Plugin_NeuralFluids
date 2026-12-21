//! Chart recipes of the final measurement pass (`sim/out/bench_final`, see `nf_final/NOTES.md`).
use crate::bar::*;
use crate::data::*;
use crate::line::*;
use crate::recipes::{by_scene, pareto, pretty, xs_of};
use crate::theme::Theme;

const CUBE: &str = "\u{b3}";

fn stage_chart(ds: &Dataset, th: &Theme, bench: &str, title: &str, subtitle: &str, x_label: &str) -> Option<String> {
    let recs: Vec<Record> = ds.records(bench).into_iter().filter(|r| r.get("ms_median").is_some()).collect();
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
            title: title.into(),
            subtitle: subtitle.into(),
            y_label: "GPU time (ms, lower is better)".into(),
            x_label: x_label.into(),
            categories: cats.iter().map(|c| pretty(c)).collect(),
            series,
            stacked: true,
            ..Default::default()
        }
        .to_svg(th),
    )
}

pub fn stage_breakdown_64(ds: &Dataset, th: &Theme) -> Option<String> {
    stage_chart(ds, th, "stage_breakdown_64", &format!("Where a step's time goes at 64{CUBE}"), "Median GPU time per stage in ms, stacked; total above each bar; plume with sphere", "Pressure projection")
}

pub fn liquid_stages(ds: &Dataset, th: &Theme) -> Option<String> {
    stage_chart(ds, th, "liquid_stages", "Where a liquid sub-step's time goes (about 1 M particles)", "Median GPU time per stage in ms, stacked; total above each bar; dam break, 2 m tank", "Liquid preset")
}

pub fn step_fps_vs_grid(ds: &Dataset, th: &Theme) -> Option<String> {
    let g = by_scene(ds, "step_vs_grid", "grid_n", "fps_pipelined");
    if g.is_empty() {
        return None;
    }
    let series = g
        .iter()
        .map(|(name, recs)| Series {
            name: pretty(name),
            points: recs.iter().map(|r| (r.get("grid_n").unwrap(), r.get("fps_pipelined").unwrap())).collect(),
            markers: true,
            ..Default::default()
        })
        .collect();
    Some(
        LineChart {
            title: "Simulation frame rate vs grid size".into(),
            subtitle: "Steps per second, simulation only, submits pipelined (no per-step sync); plume with sphere".into(),
            x_label: format!("Grid size N (N{CUBE} cells)"),
            y_label: "Steps per second (log scale, higher is better)".into(),
            log_x: true,
            log_y: true,
            x_ticks: Some(xs_of(&g, "grid_n")),
            series,
            ref_lines: vec![
                RefLine { value: 1000.0, label: "1,000 fps".into() },
                RefLine { value: 250.0, label: "250 fps".into() },
                RefLine { value: 60.0, label: "60 fps".into() },
            ],
            ..Default::default()
        }
        .to_svg(th),
    )
}

pub fn projection_pareto_128(ds: &Dataset, th: &Theme) -> Option<String> {
    pareto(ds, th, "projection_pareto_128", "residual_rel", &format!("Projection accuracy vs cost at 128{CUBE}"), "Closed loop on real solver states (4 scenes, geometric mean); dashed line is the Pareto frontier", "Relative L2 residual |Aq - D| / |D| (log scale)")
}

pub fn projection_pareto_div(ds: &Dataset, th: &Theme) -> Option<String> {
    pareto(ds, th, "projection_pareto", "div_rel", &format!("Divergence left after the projection at 64{CUBE}"), "max|div| / max|D| on real solver states (4 scenes, geometric mean); dashed line is the Pareto frontier", "max|div u| / max|D| (log scale)")
}

pub fn projection_pareto_div_128(ds: &Dataset, th: &Theme) -> Option<String> {
    pareto(ds, th, "projection_pareto_128", "div_rel", &format!("Divergence left after the projection at 128{CUBE}"), "max|div| / max|D| on real solver states (4 scenes, geometric mean); dashed line is the Pareto frontier", "max|div u| / max|D| (log scale)")
}

pub fn upscaler_pareto_nowind(ds: &Dataset, th: &Theme) -> Option<String> {
    pareto(ds, th, "upscaler_pareto", "error_excl_wind", "Upscaler error vs cost without the wind-pillar scenes", "L1 error relative to cubic interpolation (1.0), round 1 nets; wind_pillars (where nets gain 60-90 %) excluded; dashed line is the Pareto frontier", "L1 error relative to cubic + conservation (log scale)")
}

/// `<level>_n<grid>` -> (level, grid)
fn split_n(v: &str) -> Option<(String, f64)> {
    let i = v.rfind("_n")?;
    Some((v[..i].to_string(), v[i + 2..].parse().ok()?))
}

/// (categories in order of appearance, grids ascending, value by (category, grid)).
fn by_level(ds: &Dataset, bench: &str, scene: &str, metric: &str) -> (Vec<String>, Vec<f64>, Vec<Vec<f64>>) {
    let recs: Vec<Record> = ds.records(bench).into_iter().filter(|r| r.scene == scene && r.get(metric).is_some()).collect();
    let mut cats: Vec<String> = vec![];
    let mut grids: Vec<f64> = vec![];
    for r in &recs {
        if let Some((l, n)) = split_n(&r.variant) {
            if !cats.contains(&l) {
                cats.push(l);
            }
            if !grids.contains(&n) {
                grids.push(n);
            }
        }
    }
    grids.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let val = grids.iter().map(|&g| cats.iter().map(|c| recs.iter().find(|r| split_n(&r.variant) == Some((c.clone(), g))).and_then(|r| r.get(metric)).unwrap_or(f64::NAN)).collect()).collect();
    (cats, grids, val)
}

fn level_name(s: &str) -> String {
    pretty(&s.replace("_n", " n")).replace("1e-", "1e\u{2212}")
}

pub fn quality_presets(ds: &Dataset, th: &Theme) -> Option<String> {
    let (cats, grids, val) = by_level(ds, "quality_presets", "smoke_plume", "ms_median");
    if cats.is_empty() {
        return None;
    }
    Some(
        BarChart {
            title: "Quality presets: step time".into(),
            subtitle: "Median GPU ms per step (FluidPreset::of), plume with sphere; fps = 1000 / ms".into(),
            x_label: "Preset".into(),
            y_label: "Step time (ms, lower is better)".into(),
            categories: cats.iter().map(|c| pretty(c)).collect(),
            series: grids.iter().enumerate().map(|(i, g)| BarSeries { name: format!("{g:.0}{CUBE}"), values: val[i].clone() }).collect(),
            ..Default::default()
        }
        .to_svg(th),
    )
}

pub fn quality_presets_div(ds: &Dataset, th: &Theme) -> Option<String> {
    let (cats, grids, val) = by_level(ds, "quality_presets", "smoke_plume", "residual_rel");
    if cats.is_empty() {
        return None;
    }
    Some(
        BarChart {
            title: "Quality presets: divergence left".into(),
            subtitle: "max|div u| / max|D| after the projection at the end of the run, plume with sphere".into(),
            x_label: "Preset".into(),
            y_label: "max|div u| / max|D| (log scale, lower is better)".into(),
            categories: cats.iter().map(|c| pretty(c)).collect(),
            series: grids.iter().enumerate().map(|(i, g)| BarSeries { name: format!("{g:.0}{CUBE}"), values: val[i].clone() }).collect(),
            log_y: true,
            ..Default::default()
        }
        .to_svg(th),
    )
}

pub fn quality_options(ds: &Dataset, th: &Theme) -> Option<String> {
    let (cats, grids, val) = by_level(ds, "quality_options", "smoke_plume", "ms_median");
    if cats.is_empty() {
        return None;
    }
    // relative to the baseline of each grid
    let base: Vec<f64> = (0..grids.len()).map(|g| val[g][cats.iter().position(|c| c == "baseline").unwrap_or(0)]).collect();
    Some(
        BarChart {
            title: "Opt-in options: step time relative to the baseline".into(),
            subtitle: "Faithful preset (multigrid 2\u{d7}V(2,2)) plus one option, plume with sphere; 1.0 = baseline, below 1 is faster".into(),
            x_label: "Option".into(),
            y_label: "Step time / baseline step time".into(),
            categories: cats.iter().map(|c| level_name(c)).collect(),
            series: grids.iter().enumerate().map(|(i, g)| BarSeries { name: format!("{g:.0}{CUBE}"), values: val[i].iter().map(|v| v / base[i]).collect() }).collect(),
            height: 600.0,
            ..Default::default()
        }
        .to_svg(th),
    )
}

pub fn render_cost(ds: &Dataset, th: &Theme) -> Option<String> {
    let recs: Vec<Record> = ds.records("render_cost").into_iter().filter(|r| r.get("ms_median").is_some()).collect();
    if recs.is_empty() {
        return None;
    }
    // variant n<grid>_<w>x<h>_net_<on|off>
    let key = |r: &Record| -> Option<(String, bool)> {
        let (head, net) = r.variant.rsplit_once("_net_")?;
        let (n, res) = head.split_once('_')?;
        let nn: u32 = n.trim_start_matches('n').parse().ok()?;
        let (w, _) = res.split_once('x')?;
        let sc = if r.scene == "smoke_ball" { "ball" } else { "plume" };
        Some((format!("{sc} {nn}{CUBE}, {w} px wide"), net == "on"))
    };
    let mut cats: Vec<String> = vec![];
    for r in &recs {
        if let Some((c, _)) = key(r) {
            if !cats.contains(&c) {
                cats.push(c);
            }
        }
    }
    let get = |c: &str, on: bool| recs.iter().find(|r| key(r) == Some((c.to_string(), on))).and_then(|r| r.get("ms_median")).unwrap_or(f64::NAN);
    Some(
        BarChart {
            title: "Volume render cost per frame".into(),
            subtitle: "Median GPU ms of one frame (960\u{d7}540 or 1920\u{d7}1080), 1 spp, with and without the multiple-scattering network".into(),
            x_label: "Scene, volume grid and resolution".into(),
            y_label: "GPU time per frame (ms, lower is better)".into(),
            categories: cats.clone(),
            series: vec![BarSeries { name: "Network on".into(), values: cats.iter().map(|c| get(c, true)).collect() }, BarSeries { name: "Network off".into(), values: cats.iter().map(|c| get(c, false)).collect() }],
            ..Default::default()
        }
        .to_svg(th),
    )
}

pub fn liquid_render(ds: &Dataset, th: &Theme) -> Option<String> {
    let g = by_scene(ds, "liquid_render", "particles", "ms_median");
    if g.is_empty() {
        return None;
    }
    let series = g
        .iter()
        .map(|(name, recs)| Series {
            name: if name == "hero" { "Hero look".into() } else { "Classic iso-surface".into() },
            points: recs.iter().map(|r| (r.get("particles").unwrap(), r.get("ms_median").unwrap())).collect(),
            band: Some(recs.iter().map(|r| (r.get("ms_min").unwrap_or(r.get("ms_median").unwrap()), r.get("ms_p95").unwrap_or(r.get("ms_median").unwrap()))).collect()),
            markers: true,
            ..Default::default()
        })
        .collect();
    Some(
        LineChart {
            title: "Liquid render cost per frame".into(),
            subtitle: "Median GPU ms at 960\u{d7}540, 1 spp, splat + surface + shading; band is min to p95".into(),
            x_label: "Particles".into(),
            y_label: "GPU time per frame (ms, lower is better)".into(),
            log_x: true,
            log_y: true,
            x_ticks: Some(vec![500_000.0, 1_000_000.0, 3_000_000.0]),
            series,
            ref_lines: vec![RefLine { value: 16.7, label: "16.7 ms".into() }, RefLine { value: 4.0, label: "4 ms".into() }],
            ..Default::default()
        }
        .to_svg(th),
    )
}

pub fn frame_rate_model(ds: &Dataset, th: &Theme) -> Option<String> {
    let recs: Vec<Record> = ds.records("frame_model").into_iter().filter(|r| r.get("fps").is_some()).collect();
    if recs.is_empty() {
        return None;
    }
    // scene n<grid>_<level>, variant hz<h>_scale<s>
    let mut cats: Vec<(String, f64, String)> = vec![];
    for r in &recs {
        let (n, level) = r.scene.split_once('_').unwrap_or((&r.scene, ""));
        let scale = r.get("render_scale").unwrap_or(1.0);
        let key = (r.scene.clone(), scale, format!("{} {CUBE}", n.trim_start_matches('n')).replace(&format!(" {CUBE}"), CUBE) + " " + &pretty(level));
        if !cats.iter().any(|c| c.0 == key.0 && c.1 == key.1) {
            cats.push(key);
        }
    }
    let hzs = [30.0, 60.0, 120.0];
    let get = |c: &(String, f64, String), hz: f64| recs.iter().find(|r| r.scene == c.0 && r.get("render_scale") == Some(c.1) && r.get("sim_hz") == Some(hz)).and_then(|r| r.get("fps")).unwrap_or(f64::NAN);
    Some(
        BarChart {
            title: "Achievable displayed frame rate".into(),
            subtitle: "Simulation stepped at 30, 60 or 120 Hz, state blend + volume render (1 spp) every frame, measured loop, no present".into(),
            x_label: "Simulation grid, preset and render resolution".into(),
            y_label: "Frames per second (higher is better; 1,000 fps = 1 ms)".into(),
            categories: cats.iter().map(|c| format!("{}, {}", c.2, if c.1 < 1.0 { "480\u{d7}270" } else { "960\u{d7}540" })).collect(),
            series: hzs.iter().map(|&hz| BarSeries { name: format!("Sim {hz:.0} Hz"), values: cats.iter().map(|c| get(c, hz)).collect() }).collect(),
            height: 600.0,
            ..Default::default()
        }
        .to_svg(th),
    )
}
