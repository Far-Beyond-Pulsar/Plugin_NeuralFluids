//! `cargo run --release -p nf_solver --example neural_dumps_bench` : every projection kind on stored cases
//! (solver dumps of gas and liquid scenes in `sim/out/dumps`, plus synthetic cases at 1000:1 and mixed density
//! ratios), one projection from the stored warm start, measured against the stored `D` and the Exact reference.
//! Output: `sim/out/bench/dump_cases.csv` (one row per group x configuration).

#![expect(clippy::disallowed_methods)]

use nf_core::{Gpu, GpuTimer};
use nf_neural::case::{Case, AIR, FLUID};
use nf_neural::dataset::{generate, GenConfig};
use nf_neural::net::Net;
use nf_solver::casedump::*;
use nf_solver::neural::*;
use nf_solver::*;
use std::collections::HashMap;
use std::io::Write;
use std::sync::Arc;

#[derive(Clone)]
struct Cfg {
    family: &'static str,
    label: String,
    kind: ProjectionKind,
    net: u8,
    mg: Option<(u32, u32, u32)>,
}

fn configs() -> Vec<Cfg> {
    let mut v = vec![];
    let mut add = |family: &'static str, label: String, kind, net, mg| {
        v.push(Cfg {
            family,
            label,
            kind,
            net,
            mg,
        })
    };
    for it in [4u32, 8, 16, 32, 64] {
        add(
            "jacobi",
            format!("Jacobi {it}"),
            ProjectionKind::Jacobi { iters: it },
            0,
            None,
        );
    }
    for it in [1u32, 2, 4, 8, 16, 32] {
        add(
            "rbgs",
            format!("RBGS {it}"),
            ProjectionKind::Rbgs { iters: it },
            0,
            None,
        );
    }
    for n in [1u32, 2, 3] {
        add(
            "mg22",
            format!("MG {n}xV(2,2)"),
            ProjectionKind::Multigrid {
                vcycles: n,
                pre: 2,
                post: 2,
            },
            0,
            None,
        );
    }
    for n in [2u32, 3] {
        add(
            "mg11",
            format!("MG {n}xV(1,1)"),
            ProjectionKind::Multigrid {
                vcycles: n,
                pre: 1,
                post: 1,
            },
            0,
            None,
        );
    }
    for k in [0u32, 1, 2, 4, 8] {
        add(
            "neural",
            format!("Neural+{k} RBGS"),
            ProjectionKind::Neural { polish_sweeps: k },
            1,
            None,
        );
    }
    for k in [0u32, 2, 4] {
        add(
            "neural_large",
            format!("NeuralLarge+{k} RBGS"),
            ProjectionKind::Neural { polish_sweeps: k },
            2,
            None,
        );
    }
    add(
        "neural_mg",
        "Neural+1xV(2,2)".into(),
        ProjectionKind::Neural { polish_sweeps: 0 },
        1,
        Some((1, 2, 2)),
    );
    add(
        "neural_mg",
        "Neural+1xV(1,1)".into(),
        ProjectionKind::Neural { polish_sweeps: 0 },
        1,
        Some((1, 1, 1)),
    );
    add(
        "neural_mg",
        "Neural+2xV(1,1)".into(),
        ProjectionKind::Neural { polish_sweeps: 0 },
        1,
        Some((2, 1, 1)),
    );
    v
}

fn singular_of(c: &Case) -> bool {
    if c.label.contains(&AIR) {
        return false;
    }
    let [nx, ny, nz] = c.dims;
    for z in 0..nz {
        for y in 0..ny {
            for x in [0, nx] {
                let (f, i) = (
                    x + (nx + 1) * (y + ny * z),
                    if x == 0 { 0 } else { nx - 1 } + nx * (y + ny * z),
                );
                if c.bx[f] > 0.0 && c.label[i] == FLUID {
                    return false;
                }
            }
        }
    }
    for z in 0..nz {
        for x in 0..nx {
            for y in [0, ny] {
                let (f, i) = (
                    x + nx * (y + (ny + 1) * z),
                    x + nx * ((if y == 0 { 0 } else { ny - 1 }) + ny * z),
                );
                if c.by[f] > 0.0 && c.label[i] == FLUID {
                    return false;
                }
            }
        }
    }
    for y in 0..ny {
        for x in 0..nx {
            for z in [0, nz] {
                let (f, i) = (
                    x + nx * (y + ny * z),
                    x + nx * (y + ny * (if z == 0 { 0 } else { nz - 1 })),
                );
                if c.bz[f] > 0.0 && c.label[i] == FLUID {
                    return false;
                }
            }
        }
    }
    true
}

fn upload(gpu: &Arc<Gpu>, g: &mut MacBuffers, c: &Case) {
    g.singular = singular_of(c);
    gpu.upload(&g.label, &c.label);
    gpu.upload(&g.bx, &c.bx);
    gpu.upload(&g.by, &c.by);
    gpu.upload(&g.bz, &c.bz);
    gpu.upload(&g.d, &c.d);
    let qp: Vec<f32> = c
        .q_prev
        .iter()
        .zip(&c.label)
        .map(|(&q, &l)| if l == FLUID { q } else { 0.0 })
        .collect();
    gpu.upload(&g.q, &qp);
}

fn pct(v: &[f64], p: f64) -> f64 {
    if v.is_empty() {
        return f64::NAN;
    }
    let mut s = v.to_vec();
    s.sort_by(|a, b| a.total_cmp(b));
    s[((s.len() - 1) as f64 * p).round() as usize]
}

fn qerr(c: &Case, q: &[f32], singular: bool) -> f64 {
    let fl: Vec<usize> = (0..c.n()).filter(|&i| c.label[i] == FLUID).collect();
    let mean = |a: &[f32]| {
        if singular {
            fl.iter().map(|&i| a[i] as f64).sum::<f64>() / fl.len() as f64
        } else {
            0.0
        }
    };
    let (mq, mr) = (mean(q), mean(&c.q_ref));
    let (mut num, mut den) = (0.0f64, 0.0f64);
    for &i in &fl {
        num += ((q[i] as f64 - mq) - (c.q_ref[i] as f64 - mr)).powi(2);
        den += (c.q_ref[i] as f64 - mr).powi(2);
    }
    (num / den.max(1e-30)).sqrt()
}

fn main() {
    let gpu = Gpu::new().expect("no adapter");
    assert!(gpu.timestamps);
    let dumps = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../out/dumps");
    let mut files: Vec<_> = std::fs::read_dir(&dumps)
        .unwrap()
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.extension().is_some_and(|e| e == "nfpc"))
        .collect();
    files.sort();
    // groups of cases
    let mut groups: Vec<(String, Vec<Case>)> =
        vec![("gas".into(), vec![]), ("liquid".into(), vec![])];
    for (i, f) in files.iter().enumerate() {
        let name = f.file_name().unwrap().to_string_lossy().into_owned();
        let c = read_case_file(f).unwrap();
        // skip the first captured step of each run (cold start), take every 3rd file
        if i % 3 != 0 || !c.has_ref() {
            continue;
        }
        // D identically zero (a gas at rest): the relative residual is undefined, skip
        let maxd = (0..c.n())
            .filter(|&j| c.label[j] == FLUID)
            .fold(0.0f32, |a, j| a.max(c.d[j].abs()));
        if maxd < 1e-6 {
            eprintln!("skip {name}: max|D| = {maxd:e}");
            continue;
        }
        groups[if name.starts_with("gas_") { 0 } else { 1 }]
            .1
            .push(c);
    }
    let synth = |ratio: Option<f32>, n: u64, dims: [usize; 3], seed0: u64| -> Vec<Case> {
        (0..n)
            .map(|i| {
                generate(
                    seed0 + i,
                    &GenConfig {
                        force_ratio: ratio,
                        ..GenConfig::train(dims)
                    },
                )
                .case
            })
            .collect()
    };
    groups.push((
        "synthetic_1000to1_32".into(),
        synth(Some(1000.0), 24, [32, 32, 32], 5000),
    ));
    groups.push((
        "synthetic_mixed_32".into(),
        synth(None, 24, [32, 32, 32], 6000),
    ));
    groups.push((
        "synthetic_mixed_64".into(),
        synth(None, 8, [64, 64, 64], 7000),
    ));
    for (n, g) in &groups {
        eprintln!("group {n}: {} cases", g.len());
    }
    let budget = Net::from_bytes(EMBEDDED_BUDGET).unwrap();
    let large = Net::from_bytes(EMBEDDED_LARGE).unwrap();
    let path =
        std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../out/bench/dump_cases.csv");
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    let mut csv = std::fs::File::create(&path).unwrap();
    writeln!(csv, "group,family,label,n_cases,mean_cells,ms_median,ms_min,ms_max,res_l2_median,res_l2_mean,res_l2_p95,qerr_median,qerr_p95,adapter").unwrap();
    for c in &configs() {
        // per-dims state: buffers, projection, timing
        let mut per: HashMap<[usize; 3], (MacBuffers, Projection, (f64, f64, f64))> =
            HashMap::new();
        for (gname, cases) in &groups {
            let (mut res, mut qe, mut ms, mut cells) = (vec![], vec![], vec![], 0.0);
            let (mut tmin, mut tmax) = (f64::MAX, 0.0f64);
            for case in cases {
                let d = case.dims;
                let e = per.entry(d).or_insert_with(|| {
                    let dims = d.map(|x| x as u32);
                    let mut p = Projection::new(&gpu, dims, c.kind);
                    match c.net {
                        1 => p.install_neural(&budget).unwrap(),
                        2 => p.install_neural(&large).unwrap(),
                        _ => {}
                    }
                    p.neural_mg = c.mg;
                    let g = MacBuffers::new(&gpu, dims);
                    (g, p, (f64::NAN, 0.0, 0.0))
                });
                if e.2 .0.is_nan() {
                    // time this size once on this case (warm-up first, best of 3 blocks of 50)
                    upload(&gpu, &mut e.0, case);
                    for _ in 0..150 {
                        let mut enc = gpu.device.create_command_encoder(&Default::default());
                        e.1.encode_neural_solve(&mut enc, &e.0).unwrap();
                        gpu.queue.submit([enc.finish()]);
                    }
                    gpu.sync();
                    let mut timer = GpuTimer::new(&gpu, 2);
                    let mut best: Vec<f64> = vec![];
                    for _ in 0..3 {
                        let mut v = vec![];
                        for _ in 0..50 {
                            timer.reset();
                            let mut enc = gpu.device.create_command_encoder(&Default::default());
                            timer.mark(&mut enc);
                            e.1.encode_neural_solve(&mut enc, &e.0).unwrap();
                            timer.mark(&mut enc);
                            timer.resolve(&mut enc);
                            gpu.queue.submit([enc.finish()]);
                            v.extend(timer.read(&gpu));
                        }
                        if best.is_empty() || pct(&v, 0.5) < pct(&best, 0.5) {
                            best = v;
                        }
                    }
                    e.2 = (pct(&best, 0.5), pct(&best, 0.0), pct(&best, 1.0));
                }
                upload(&gpu, &mut e.0, case);
                let mut enc = gpu.device.create_command_encoder(&Default::default());
                e.1.encode_neural_solve(&mut enc, &e.0).unwrap();
                gpu.queue.submit([enc.finish()]);
                let q: Vec<f32> = gpu.read(&e.0.q, case.n());
                let mut cc = case.clone();
                let ref_save = std::mem::replace(&mut cc.q_ref, q.clone());
                let st = case_stat(&cc);
                res.push(st.res_ref);
                qe.push(qerr(case, &q, e.0.singular));
                let _ = ref_save;
                ms.push(e.2 .0);
                tmin = tmin.min(e.2 .1);
                tmax = tmax.max(e.2 .2);
                cells += case.n() as f64;
            }
            let n = cases.len().max(1) as f64;
            let row = format!(
                "{gname},{},\"{}\",{},{:.0},{:.4},{:.4},{:.4},{:.4e},{:.4e},{:.4e},{:.4e},{:.4e},{}",
                c.family, c.label, cases.len(), cells / n, pct(&ms, 0.5), tmin, tmax, pct(&res, 0.5), res.iter().sum::<f64>() / res.len().max(1) as f64, pct(&res, 0.95), pct(&qe, 0.5), pct(&qe, 0.95), gpu.adapter_name
            );
            writeln!(csv, "{row}").unwrap();
            eprintln!(
                "{gname:22} {:20} {:7.3} ms  res med {:.2e} p95 {:.2e}  qerr med {:.2e}",
                c.label,
                pct(&ms, 0.5),
                pct(&res, 0.5),
                pct(&res, 0.95),
                pct(&qe, 0.5)
            );
        }
    }
}
