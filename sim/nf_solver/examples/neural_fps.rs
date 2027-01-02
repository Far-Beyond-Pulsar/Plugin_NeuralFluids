//! `cargo run --release -p nf_solver --example neural_fps` : whole-step cost and fps of the smoke plume at
//! 32^3 .. 128^3 for each projection kind. One sub-step per step (no readback in the step); 60 single steps with a
//! device sync each (median / min / max) and 100 steps pipelined with one sync (fps). Output: `sim/out/bench/step_cost.csv`.

#![expect(clippy::disallowed_methods)]

use nf_core::Gpu;
use nf_neural::net::Net;
use nf_solver::neural::*;
use nf_solver::*;
use std::io::Write;
use std::time::Instant;

fn pct(v: &mut [f64], p: f64) -> f64 {
    v.sort_by(|a, b| a.total_cmp(b));
    v[((v.len() - 1) as f64 * p).round() as usize]
}

fn gpu_util() -> u32 {
    std::process::Command::new("nvidia-smi")
        .args([
            "--query-gpu=utilization.gpu",
            "--format=csv,noheader,nounits",
        ])
        .output()
        .ok()
        .and_then(|o| {
            String::from_utf8_lossy(&o.stdout)
                .lines()
                .next()?
                .trim()
                .parse()
                .ok()
        })
        .unwrap_or(0)
}

fn main() {
    let gpu = Gpu::new().expect("no adapter");
    let path =
        std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../out/bench/step_cost.csv");
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    let mut csv = std::fs::File::create(&path).unwrap();
    writeln!(csv, "kind,grid,scene,n_runs,step_ms_median,step_ms_min,step_ms_max,pipelined_ms_per_step,fps_pipelined,gpu_util_before,adapter").unwrap();
    let budget = Net::from_bytes(EMBEDDED_BUDGET).unwrap();
    let kinds: Vec<(&str, ProjectionKind, u8, Option<(u32, u32, u32)>)> = vec![
        ("Jacobi 20", ProjectionKind::Jacobi { iters: 20 }, 0, None),
        ("RBGS 20", ProjectionKind::Rbgs { iters: 20 }, 0, None),
        (
            "MG 1xV(2,2)",
            ProjectionKind::Multigrid {
                vcycles: 1,
                pre: 2,
                post: 2,
            },
            0,
            None,
        ),
        (
            "MG 2xV(2,2)",
            ProjectionKind::Multigrid {
                vcycles: 2,
                pre: 2,
                post: 2,
            },
            0,
            None,
        ),
        (
            "Neural+0 RBGS",
            ProjectionKind::Neural { polish_sweeps: 0 },
            1,
            None,
        ),
        (
            "Neural+2 RBGS",
            ProjectionKind::Neural { polish_sweeps: 2 },
            1,
            None,
        ),
        (
            "Neural+1xV(2,2)",
            ProjectionKind::Neural { polish_sweeps: 0 },
            1,
            Some((1, 2, 2)),
        ),
        ("Exact PCG", ProjectionKind::Exact, 0, None),
    ];
    for n in [32u32, 48, 64, 96, 128] {
        for (name, kind, net, mg) in &kinds {
            let mut s = scenes::smoke_plume(&gpu, [n, n, n]);
            s.cfg.substeps = Some(1);
            s.set_projection(*kind);
            if *net == 1 {
                s.proj.install_neural(&budget).unwrap();
            }
            s.proj.neural_mg = *mg;
            for _ in 0..30 {
                s.step(0.02);
            }
            gpu.sync();
            // utilisation caused by other processes: sampled 1.2 s after our own work ended; wait and retry while above 30 percent
            let mut util = 0;
            for t in 0..4 {
                std::thread::sleep(std::time::Duration::from_millis(1200));
                util = gpu_util();
                if util <= 30 || t == 3 {
                    break;
                }
                std::thread::sleep(std::time::Duration::from_secs(4));
            }
            let mut best: Option<(Vec<f64>, f64)> = None;
            for _ in 0..3 {
                let mut v = vec![];
                for _ in 0..60 {
                    let t0 = Instant::now();
                    s.step(0.02);
                    gpu.sync();
                    v.push(t0.elapsed().as_secs_f64() * 1e3);
                }
                gpu.sync();
                let t0 = Instant::now();
                for _ in 0..100 {
                    s.step(0.02);
                }
                gpu.sync();
                let pipe = t0.elapsed().as_secs_f64() * 1e3 / 100.0;
                if best
                    .as_ref()
                    .is_none_or(|(b, _)| pct(&mut v.clone(), 0.5) < pct(&mut b.clone(), 0.5))
                {
                    best = Some((v, pipe));
                }
            }
            let (mut v, pipe) = best.unwrap();
            let (med, mn, mx) = (pct(&mut v, 0.5), pct(&mut v, 0.0), pct(&mut v, 1.0));
            writeln!(csv, "\"{name}\",{n}x{n}x{n},smoke_plume,{},{med:.3},{mn:.3},{mx:.3},{pipe:.3},{:.1},{util},{}", v.len(), 1000.0 / pipe, gpu.adapter_name).unwrap();
            csv.flush().unwrap();
            eprintln!("{n}^3 {name:18} step {med:7.3} ms (min {mn:.3} max {mx:.3}) pipelined {pipe:.3} ms = {:.0} fps  gpu {util}%", 1000.0 / pipe);
        }
    }
}
