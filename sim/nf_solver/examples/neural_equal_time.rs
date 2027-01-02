//! `cargo run --release -p nf_solver --example neural_equal_time -- [tier ...]` (tiers: 64, 128; default both).
//! Closed-loop benchmark of every projection kind inside the live simulation: 100 steps per (scene, kind), accuracy
//! sampled every 10 steps (max|div|/max|D| after projection, L2 and max relative residual), GPU time of the
//! projection stage (timestamp queries, median / min / max of 60 runs) on the final state.
//! Output: `sim/out/bench/closed_loop.csv` (one row per scene x configuration), appended per row.

#![expect(clippy::disallowed_methods)]

use nf_core::{Gpu, GpuTimer};
use nf_neural::net::Net;
use nf_solver::neural::*;
use nf_solver::*;
use std::io::Write;
use std::sync::Arc;

#[derive(Clone)]
struct Cfg {
    family: &'static str,
    label: String,
    kind: ProjectionKind,
    /// 0 none, 1 budget net, 2 large net
    net: u8,
    mg: Option<(u32, u32, u32)>,
}

fn configs() -> Vec<Cfg> {
    let mut v = vec![Cfg {
        family: "overhead",
        label: "div+grad only".into(),
        kind: ProjectionKind::Jacobi { iters: 0 },
        net: 0,
        mg: None,
    }];
    for it in [4u32, 8, 16, 32, 64, 128] {
        v.push(Cfg {
            family: "jacobi",
            label: format!("Jacobi {it}"),
            kind: ProjectionKind::Jacobi { iters: it },
            net: 0,
            mg: None,
        });
    }
    for it in [1u32, 2, 4, 8, 16, 32] {
        v.push(Cfg {
            family: "rbgs",
            label: format!("RBGS {it}"),
            kind: ProjectionKind::Rbgs { iters: it },
            net: 0,
            mg: None,
        });
    }
    for n in [1u32, 2, 3, 4] {
        v.push(Cfg {
            family: "mg22",
            label: format!("MG {n}xV(2,2)"),
            kind: ProjectionKind::Multigrid {
                vcycles: n,
                pre: 2,
                post: 2,
            },
            net: 0,
            mg: None,
        });
    }
    for n in [1u32, 2, 3, 4] {
        v.push(Cfg {
            family: "mg11",
            label: format!("MG {n}xV(1,1)"),
            kind: ProjectionKind::Multigrid {
                vcycles: n,
                pre: 1,
                post: 1,
            },
            net: 0,
            mg: None,
        });
    }
    for k in [0u32, 1, 2, 4, 8] {
        v.push(Cfg {
            family: "neural",
            label: format!("Neural+{k} RBGS"),
            kind: ProjectionKind::Neural { polish_sweeps: k },
            net: 1,
            mg: None,
        });
    }
    for k in [0u32, 2, 4] {
        v.push(Cfg {
            family: "neural_large",
            label: format!("NeuralLarge+{k} RBGS"),
            kind: ProjectionKind::Neural { polish_sweeps: k },
            net: 2,
            mg: None,
        });
    }
    v.push(Cfg {
        family: "neural_mg",
        label: "Neural+1xV(2,2)".into(),
        kind: ProjectionKind::Neural { polish_sweeps: 0 },
        net: 1,
        mg: Some((1, 2, 2)),
    });
    v.push(Cfg {
        family: "neural_mg",
        label: "Neural+1xV(1,1)".into(),
        kind: ProjectionKind::Neural { polish_sweeps: 0 },
        net: 1,
        mg: Some((1, 1, 1)),
    });
    v.push(Cfg {
        family: "neural_mg",
        label: "Neural+2xV(1,1)".into(),
        kind: ProjectionKind::Neural { polish_sweeps: 0 },
        net: 1,
        mg: Some((2, 1, 1)),
    });
    v.push(Cfg {
        family: "exact",
        label: "Exact PCG".into(),
        kind: ProjectionKind::Exact,
        net: 0,
        mg: None,
    });
    v
}

type Build = fn(&Arc<Gpu>, [u32; 3]) -> FluidSystem;

fn scenes_for(tier: u32) -> Vec<(&'static str, Build, f32, [u32; 3])> {
    if tier == 64 {
        vec![
            ("smoke_plume", scenes::smoke_plume, 0.02, [64, 64, 64]),
            ("hot_plume", scenes::hot_plume, 0.02, [64, 64, 64]),
            (
                "rayleigh_taylor",
                scenes::rayleigh_taylor,
                0.005,
                [64, 64, 64],
            ),
            ("vortex_ring", scenes::vortex_ring, 0.02, [64, 64, 64]),
            ("pillars", scenes::pillars, 0.02, [96, 32, 32]),
            ("gas_pour", scenes::gas_pour, 0.02, [96, 64, 16]),
        ]
    } else {
        vec![
            ("smoke_plume", scenes::smoke_plume, 0.02, [128, 128, 128]),
            ("hot_plume", scenes::hot_plume, 0.02, [128, 128, 128]),
            (
                "rayleigh_taylor",
                scenes::rayleigh_taylor,
                0.005,
                [128, 128, 128],
            ),
            ("vortex_ring", scenes::vortex_ring, 0.02, [128, 128, 128]),
            ("pillars", scenes::pillars, 0.02, [128, 64, 64]),
            ("gas_pour", scenes::gas_pour, 0.02, [128, 96, 32]),
        ]
    }
}

fn gpu_util() -> Option<u32> {
    let o = std::process::Command::new("nvidia-smi")
        .args([
            "--query-gpu=utilization.gpu",
            "--format=csv,noheader,nounits",
        ])
        .output()
        .ok()?;
    String::from_utf8_lossy(&o.stdout)
        .lines()
        .next()?
        .trim()
        .parse()
        .ok()
}

/// Idle-probe: wait for the previous work to drain and sample the utilisation other processes cause; retry
/// while above 30 percent (up to `tries`). Returns (util, busy flag).
fn quiet_probe(gpu: &Gpu, tries: u32) -> (u32, bool) {
    let mut u = 0;
    for t in 0..tries {
        gpu.sync();
        std::thread::sleep(std::time::Duration::from_millis(1200));
        u = gpu_util().unwrap_or(0);
        if u <= 30 {
            return (u, false);
        }
        if t + 1 < tries {
            std::thread::sleep(std::time::Duration::from_secs(4));
        }
    }
    (u, true)
}

fn pct(v: &mut [f64], p: f64) -> f64 {
    if v.is_empty() {
        return f64::NAN;
    }
    v.sort_by(|a, b| a.total_cmp(b));
    v[((v.len() - 1) as f64 * p).round() as usize]
}

fn time_projection(s: &mut FluidSystem, reps: usize) -> Vec<f64> {
    let gpu = s.gpu.clone();
    // warm-up: ramp the GPU clocks (short bursts run at idle clocks otherwise)
    for _ in 0..150 {
        let mut enc = gpu.device.create_command_encoder(&Default::default());
        s.proj.encode(&mut enc, &s.g).unwrap();
        gpu.queue.submit([enc.finish()]);
    }
    gpu.sync();
    let mut timer = GpuTimer::new(&gpu, 2);
    let mut v = vec![];
    for i in 0..reps + 3 {
        timer.reset();
        let mut enc = gpu.device.create_command_encoder(&Default::default());
        timer.mark(&mut enc);
        s.proj.encode(&mut enc, &s.g).unwrap();
        timer.mark(&mut enc);
        timer.resolve(&mut enc);
        gpu.queue.submit([enc.finish()]);
        let t = timer.read(&gpu);
        if i >= 3 {
            if let Some(t) = t.first() {
                v.push(*t);
            }
        }
    }
    v
}

fn main() {
    let gpu = Gpu::new().expect("no adapter");
    assert!(gpu.timestamps, "timestamp queries needed");
    let only: Option<Vec<String>> = std::env::args().find_map(|a| {
        a.strip_prefix("--scenes=")
            .map(|s| s.split(',').map(String::from).collect())
    });
    let tiers: Vec<u32> = std::env::args()
        .skip(1)
        .filter_map(|a| a.parse().ok())
        .collect();
    let tiers = if tiers.is_empty() {
        vec![64, 128]
    } else {
        tiers
    };
    let path =
        std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../out/bench/closed_loop.csv");
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    let new = !path.exists();
    let mut csv = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&path)
        .unwrap();
    if new {
        writeln!(csv, "family,label,kind,net,grid,scene,steps,samples,n_runs,ms_median,ms_min,ms_max,overhead_ms_median,solve_ms_median,div_over_maxD_median,div_over_maxD_p95,div_over_maxD_max,l2_res_median,l2_res_p95,l2_res_max,maxres_over_maxD_median,gpu_util_before,busy,gpu_util_after_idle,adapter").unwrap();
    }
    let budget = Net::from_bytes(EMBEDDED_BUDGET).unwrap();
    let large = Net::from_bytes(EMBEDDED_LARGE).unwrap();
    let cfgs = configs();
    for tier in tiers {
        for (name, build, dt, dims) in scenes_for(tier) {
            if only.as_ref().is_some_and(|o| !o.iter().any(|x| x == name)) {
                continue;
            }
            eprintln!("=== {name} {dims:?}");
            let mut overhead = f64::NAN;
            let (mut util_before, mut busy) = quiet_probe(&gpu, 3);
            for c in &cfgs {
                let mut s = build(&gpu, dims);
                s.set_projection(c.kind);
                match c.net {
                    1 => s.proj.install_neural(&budget).unwrap(),
                    2 => s.proj.install_neural(&large).unwrap(),
                    _ => {}
                }
                s.proj.neural_mg = c.mg;
                let steps = 100;
                let (mut div, mut l2, mut mres) = (vec![], vec![], vec![]);
                for k in 1..=steps {
                    s.step(dt);
                    if k % 10 == 0 {
                        let st = s.proj.residual(&s.g);
                        let md = st.max_d.max(1e-20) as f64;
                        div.push(st.max_div_after as f64 / md);
                        l2.push(st.l2_residual / st.l2_d.max(1e-20));
                        mres.push(st.max_residual as f64 / md);
                    }
                }
                gpu.sync();
                let mut t;
                let mut attempt = 0;
                let (u_after, busy_after);
                loop {
                    // best of 3 blocks of 60 runs (lowest median): other processes only ever add time
                    let mut best: Vec<f64> = vec![];
                    for _ in 0..3 {
                        let b = time_projection(&mut s, 60);
                        if best.is_empty() || pct(&mut b.clone(), 0.5) < pct(&mut best.clone(), 0.5)
                        {
                            best = b;
                        }
                    }
                    t = best;
                    // utilisation caused by other processes, probed 1.2 s after our work ended; the next run's "before"
                    let (ua, ba) = quiet_probe(&gpu, 1);
                    attempt += 1;
                    if (busy || ba) && attempt < 3 {
                        eprintln!(
                            "  GPU busy (before {util_before}%, after {ua}%): repeating the timing"
                        );
                        let (ub, bb) = quiet_probe(&gpu, 3);
                        util_before = ub;
                        busy = bb;
                        continue;
                    }
                    u_after = ua;
                    busy_after = ba;
                    break;
                }
                let med = pct(&mut t, 0.5);
                let (mn, mx) = (pct(&mut t, 0.0), pct(&mut t, 1.0));
                if c.family == "overhead" {
                    overhead = med;
                }
                let row = format!(
                    "{},\"{}\",\"{:?}\",{},{}x{}x{},{},{},{},{},{:.4},{:.4},{:.4},{:.4},{:.4},{:.4e},{:.4e},{:.4e},{:.4e},{:.4e},{:.4e},{:.4e},{},{},{},{}",
                    c.family, c.label, c.kind, c.net, dims[0], dims[1], dims[2], name, steps, div.len(), t.len(), med, mn, mx, overhead, med - overhead,
                    pct(&mut div, 0.5), pct(&mut div, 0.95), pct(&mut div, 1.0), pct(&mut l2, 0.5), pct(&mut l2, 0.95), pct(&mut l2, 1.0), pct(&mut mres, 0.5), util_before, busy as u8, "", gpu.adapter_name
                );
                let row = row.replacen(
                    &format!(",{util_before},{},,", busy as u8),
                    &format!(",{util_before},{},{u_after},", busy as u8),
                    1,
                );
                writeln!(csv, "{row}").unwrap();
                csv.flush().unwrap();
                eprintln!("{:22} {med:7.3} ms (min {mn:.3} max {mx:.3}) div/|D| med {:.2e} p95 {:.2e}  l2res med {:.2e}  gpu {util_before}%{}", c.label, pct(&mut div, 0.5), pct(&mut div, 0.95), pct(&mut l2, 0.5), if busy { " BUSY" } else { "" });
                // a busy probe: retry that configuration's timing once the GPU is quiet is not automatic; the flag is in the CSV
                util_before = u_after;
                busy = busy_after;
            }
        }
    }
}
