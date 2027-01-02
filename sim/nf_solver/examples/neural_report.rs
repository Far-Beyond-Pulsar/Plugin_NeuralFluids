//! `cargo run --release -p nf_solver --example neural_report` : reads the CSVs of `sim/out/bench/` and writes
//! `sim/out/bench/tables.md` (equal-time tables, step cost). CPU only. Also rewrites `closed_loop.csv` with
//! quoted label / kind fields if the benchmark wrote them unquoted (labels like `V(2,2)` contain commas).

#![expect(clippy::disallowed_methods)]

use std::collections::BTreeMap;
use std::fmt::Write as _;

fn split_csv(line: &str) -> Vec<String> {
    let mut out = vec![];
    let (mut cur, mut q) = (String::new(), false);
    for ch in line.chars() {
        match ch {
            '"' => q = !q,
            ',' if !q => out.push(std::mem::take(&mut cur)),
            c => cur.push(c),
        }
    }
    out.push(cur);
    out
}

/// closed_loop.csv: header has 25 columns; `family,label,kind,net,grid,...`. Unquoted rows have extra commas in
/// label / kind; the 21 columns from `grid` on are fixed.
fn normalise_closed(path: &std::path::Path) -> Vec<Vec<String>> {
    let txt = std::fs::read_to_string(path).unwrap();
    let mut rows = vec![];
    let mut fixed = String::new();
    for (i, line) in txt.lines().enumerate() {
        if i == 0 {
            fixed.push_str(line);
            fixed.push('\n');
            continue;
        }
        let f: Vec<String> = if line.contains('"') {
            split_csv(line)
        } else {
            let all: Vec<&str> = line.split(',').collect();
            let n = all.len();
            let tail = &all[n - 21..];
            let head = &all[..n - 21];
            // head = family, label..., kind..., net
            let family = head[0];
            let net = head[head.len() - 1];
            let mid = head[1..head.len() - 1].join(",");
            let k = ["Jacobi {", "Rbgs {", "Multigrid {", "Neural {", "Exact"]
                .iter()
                .filter_map(|p| mid.find(p))
                .min()
                .unwrap();
            let (label, kind) = (
                mid[..k].trim_end_matches(',').to_string(),
                mid[k..].to_string(),
            );
            let mut v = vec![family.to_string(), label, kind, net.to_string()];
            v.extend(tail.iter().map(|s| s.to_string()));
            v
        };
        let q = |s: &str| {
            if s.contains(',') {
                format!("\"{s}\"")
            } else {
                s.to_string()
            }
        };
        fixed.push_str(&f.iter().map(|s| q(s)).collect::<Vec<_>>().join(","));
        fixed.push('\n');
        rows.push(f);
    }
    std::fs::write(path, fixed).unwrap();
    rows
}

fn tier_of(grid: &str) -> String {
    grid.to_string()
}

fn cells_of(grid: &str) -> usize {
    grid.split('x')
        .filter_map(|v| v.parse::<usize>().ok())
        .product()
}

fn fnum(s: &str) -> f64 {
    s.parse().unwrap_or(f64::NAN)
}

fn geomean(v: &[f64]) -> f64 {
    let v: Vec<f64> = v
        .iter()
        .copied()
        .filter(|x| x.is_finite() && *x > 0.0)
        .collect();
    (v.iter().map(|x| x.ln()).sum::<f64>() / v.len().max(1) as f64).exp()
}

fn main() {
    let dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../out/bench");
    let mut md = String::new();
    // ---------------- closed loop
    let rows = normalise_closed(&dir.join("closed_loop.csv"));
    // columns: 0 family 1 label 2 kind 3 net 4 grid 5 scene 6 steps 7 samples 8 n_runs 9 ms_median 10 ms_min 11 ms_max 12 overhead 13 solve 14 div_med 15 div_p95 16 div_max 17 l2_med 18 l2_p95 19 l2_max 20 maxres_med 21 util_before 22 busy ...
    let mut by_scene: BTreeMap<(String, String), Vec<&Vec<String>>> = BTreeMap::new();
    for r in &rows {
        by_scene
            .entry((tier_of(&r[4]), format!("{} {}", r[5], r[4])))
            .or_default()
            .push(r);
    }
    let fams = [
        "jacobi",
        "rbgs",
        "mg22",
        "mg11",
        "neural",
        "neural_large",
        "neural_mg",
    ];
    let budgets = |grid: &str| -> Vec<f64> {
        match cells_of(grid) {
            c if c >= 2_000_000 => vec![0.25, 0.5, 1.0, 2.0],
            c if c >= 500_000 => vec![0.1, 0.2, 0.4, 0.8],
            c if c >= 250_000 => vec![0.1, 0.2, 0.3, 0.5],
            _ => vec![0.05, 0.1, 0.2, 0.4],
        }
    };
    // per (grid): geometric mean over scenes of the best-family accuracy at each budget
    let mut grids: Vec<String> = by_scene.keys().map(|k| k.0.clone()).collect();
    grids.sort();
    grids.dedup();
    for grid in &grids {
        let scenes: Vec<&(String, String)> = by_scene.keys().filter(|k| &k.0 == grid).collect();
        let bud = budgets(grid);
        let _ = writeln!(md, "\n## Closed loop, {grid}: best configuration per family within a projection-time budget\n");
        let _ = writeln!(md, "Time = whole projection stage (divergence + solve + gradient), GPU timestamps, best of 3 blocks of 60 runs. Metric = `max|div| / max|D|` after projection (median over 10 samples of a 100-step run), geometric mean over the scenes listed below; `res` = L2 relative residual.\n");
        let _ = writeln!(
            md,
            "Scenes: {}\n",
            scenes
                .iter()
                .map(|s| s.1.clone())
                .collect::<Vec<_>>()
                .join(", ")
        );
        let mut hdr = String::from("| family |");
        let mut sep = String::from("|---|");
        for b in &bud {
            let _ = write!(hdr, " <= {b} ms |");
            sep.push_str("---|");
        }
        let _ = writeln!(md, "{hdr}\n{sep}");
        for fam in fams {
            let mut line = format!("| {fam} |");
            for &b in &bud {
                // choose per scene the best config within budget, but report one config per family: the one
                // with the best geometric-mean accuracy among configs whose median time (over scenes) <= b
                let mut cands: BTreeMap<String, (Vec<f64>, Vec<f64>, Vec<f64>)> = BTreeMap::new();
                for sc in &scenes {
                    for r in &by_scene[*sc] {
                        if r[0] == fam {
                            let e = cands.entry(r[1].clone()).or_default();
                            e.0.push(fnum(&r[9]));
                            e.1.push(fnum(&r[14]));
                            e.2.push(fnum(&r[17]));
                        }
                    }
                }
                let mut best: Option<(String, f64, f64, f64)> = None;
                for (lab, (t, d, l)) in &cands {
                    let tm = geomean(t);
                    if tm <= b {
                        let (dm, lm) = (geomean(d), geomean(l));
                        if best.as_ref().is_none_or(|x| dm < x.1) {
                            best = Some((lab.clone(), dm, lm, tm));
                        }
                    }
                }
                match best {
                    Some((l, d, r, t)) => {
                        let _ = write!(line, " {l} ({t:.2} ms): div {d:.1e}, res {r:.1e} |");
                    }
                    None => line.push_str(" (none fits) |"),
                }
            }
            let _ = writeln!(md, "{line}");
        }
        // full per-config table (geometric means over scenes)
        let _ = writeln!(
            md,
            "\n### All configurations, {grid} (geometric mean over scenes)\n"
        );
        let _ = writeln!(md, "| config | ms (median) | solve ms | div/maxD median | div/maxD p95 | L2 res median | busy runs |\n|---|---|---|---|---|---|---|");
        let mut labs: Vec<(String, String)> = vec![];
        for r in &rows {
            if tier_of(&r[4]) == *grid && !labs.iter().any(|l| l.1 == r[1]) {
                labs.push((r[0].clone(), r[1].clone()));
            }
        }
        for (fam, lab) in labs {
            let sel: Vec<&Vec<String>> = rows
                .iter()
                .filter(|r| tier_of(&r[4]) == *grid && r[1] == lab)
                .collect();
            let g = |c: usize| geomean(&sel.iter().map(|r| fnum(&r[c])).collect::<Vec<_>>());
            let busy = sel.iter().filter(|r| r[22] == "1").count();
            let _ = writeln!(
                md,
                "| {fam}: {lab} | {:.3} | {:.3} | {:.2e} | {:.2e} | {:.2e} | {busy}/{} |",
                g(9),
                g(13).max(0.0),
                g(14),
                g(15),
                g(17),
                sel.len()
            );
        }
    }
    // ---------------- dump cases
    if let Ok(txt) = std::fs::read_to_string(dir.join("dump_cases.csv")) {
        let _ = writeln!(
            md,
            "\n## Stored cases (one projection from the stored warm start)\n"
        );
        let mut rows: Vec<Vec<String>> = vec![];
        for (i, l) in txt.lines().enumerate() {
            if i > 0 {
                rows.push(split_csv(l));
            }
        }
        let rows = rows;
        // columns: 0 group 1 family 2 label 3 n_cases 4 mean_cells 5 ms_med 6 ms_min 7 ms_max 8 res_med 9 res_mean 10 res_p95 11 qerr_med 12 qerr_p95 13 adapter
        let mut groups: Vec<String> = vec![];
        for r in &rows {
            if !groups.contains(&r[0]) {
                groups.push(r[0].clone());
            }
        }
        for g in groups {
            let sel: Vec<&Vec<String>> = rows.iter().filter(|r| r[0] == g).collect();
            let cells = fnum(&sel[0][4]);
            let _ = writeln!(
                md,
                "\n### {g} ({} cases, mean {:.0} cells)\n",
                sel[0][3], cells
            );
            let _ = writeln!(md, "| config | ms | L2 residual median | L2 residual p95 | q error median |\n|---|---|---|---|---|");
            for r in sel {
                let _ = writeln!(
                    md,
                    "| {} | {:.3} | {} | {} | {} |",
                    r[2],
                    fnum(&r[5]),
                    r[8],
                    r[10],
                    r[11]
                );
            }
        }
    }
    // ---------------- step cost
    if let Ok(txt) = std::fs::read_to_string(dir.join("step_cost.csv")) {
        let _ = writeln!(
            md,
            "\n## Whole-step cost (smoke plume, one sub-step, pipelined fps)\n"
        );
        let mut kinds: Vec<String> = vec![];
        let mut table: BTreeMap<(String, String), (f64, f64)> = BTreeMap::new();
        let mut grids: Vec<String> = vec![];
        for l in txt.lines().skip(1) {
            let f = split_csv(l);
            if !kinds.contains(&f[0]) {
                kinds.push(f[0].clone());
            }
            if !grids.contains(&f[1]) {
                grids.push(f[1].clone());
            }
            table.insert((f[0].clone(), f[1].clone()), (fnum(&f[4]), fnum(&f[7])));
        }
        let mut h = String::from("| kind |");
        let mut s = String::from("|---|");
        for g in &grids {
            let _ = write!(h, " {g} |");
            s.push_str("---|");
        }
        let _ = writeln!(md, "{h}\n{s}");
        for k in kinds {
            let mut line = format!("| {k} |");
            for g in &grids {
                match table.get(&(k.clone(), g.clone())) {
                    Some((m, p)) => {
                        let _ = write!(
                            line,
                            " {m:.2} ms synced / {p:.2} ms pipelined ({:.0} fps) |",
                            1000.0 / p
                        );
                    }
                    None => line.push_str(" - |"),
                }
            }
            let _ = writeln!(md, "{line}");
        }
    }
    std::fs::write(dir.join("tables.md"), &md).unwrap();
    println!("{md}");
}
