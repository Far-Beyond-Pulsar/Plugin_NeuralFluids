//! Trainer: `cargo run -p nf_neural --release --bin train -- --steps 6000 ...`
//! `--eval-only <weights.nfw>` prints the full held-out tables (32^3, 64^3, density ratio 1000:1).

// The trainer reads and writes its own weights, logs and cases at the paths its command line
// names, never a project file (Pulsar: architecture/std-fs-allowed.txt).
#![allow(clippy::disallowed_methods)]

use nf_neural::case::Case;
use nf_neural::dataset::{generate, GenConfig};
use nf_neural::dump;
use nf_neural::eval::{evaluate, loss_and_grad, EvalReport, LossCfg, LossOut};
use nf_neural::net::{macs_per_cell, param_count, Adam, Net, NetConfig};
use rayon::prelude::*;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::Instant;

/// The engine's capped log (`engine_fs::disk_budget::CappedLog`), compiled from its own file: it uses only `std`,
/// and depending on `engine_fs` would put the engine's crates into this standalone workspace.
#[path = "../../../../../../../../crates/core/engine_fs/src/disk_budget/capped_log.rs"]
mod capped_log;
mod real;

/// Bytes per segment of `train_log.csv` (at most three segments are kept).
const LOG_SEGMENT_BYTES: u64 = 8 << 20;

struct Args {
    steps: usize,
    batch: usize,
    lr: f32,
    lr_min: f32,
    warmup: usize,
    chunk: usize,
    steps_per_chunk: usize,
    eval_every: usize,
    seed: u64,
    out: PathBuf,
    eval_dir: PathBuf,
    resume: Option<PathBuf>,
    eval_only: Option<PathBuf>,
    widths: Vec<usize>,
    enc: Vec<usize>,
    dec: Vec<usize>,
    in_ch: usize,
    w_sup: f32,
    w_res: f32,
    w_pol: f32,
    clip: f32,
    train_dim: usize,
    max_log10: f32,
}

fn list(s: &str) -> Vec<usize> {
    s.split(',').map(|v| v.trim().parse().unwrap()).collect()
}

fn parse() -> Args {
    let mut a = Args {
        steps: 4000,
        batch: 16,
        lr: 2e-3,
        lr_min: 2e-5,
        warmup: 100,
        chunk: 384,
        steps_per_chunk: 48,
        eval_every: 250,
        seed: 1,
        out: PathBuf::from("out/nf_neural"),
        eval_dir: PathBuf::from("out/nf_neural/eval_sets"),
        resume: None,
        eval_only: None,
        widths: vec![4, 8, 16, 24],
        enc: vec![1, 1, 1, 1],
        dec: vec![1, 1, 1, 1],
        in_ch: 10,
        w_sup: 1.0,
        w_res: 1.0,
        w_pol: 1.0,
        clip: 10.0,
        train_dim: 32,
        max_log10: 3.0,
    };
    let argv: Vec<String> = std::env::args().skip(1).collect();
    let mut i = 0;
    while i < argv.len() {
        let k = argv[i].as_str();
        let v = argv.get(i + 1).cloned().unwrap_or_default();
        match k {
            "--steps" => a.steps = v.parse().unwrap(),
            "--batch" => a.batch = v.parse().unwrap(),
            "--lr" => a.lr = v.parse().unwrap(),
            "--lr-min" => a.lr_min = v.parse().unwrap(),
            "--warmup" => a.warmup = v.parse().unwrap(),
            "--chunk" => a.chunk = v.parse().unwrap(),
            "--steps-per-chunk" => a.steps_per_chunk = v.parse().unwrap(),
            "--eval-every" => a.eval_every = v.parse().unwrap(),
            "--seed" => a.seed = v.parse().unwrap(),
            "--out" => a.out = PathBuf::from(v),
            "--eval-dir" => a.eval_dir = PathBuf::from(v),
            "--resume" => a.resume = Some(PathBuf::from(v)),
            "--eval-only" => a.eval_only = Some(PathBuf::from(v)),
            "--widths" => a.widths = list(&v),
            "--enc" => a.enc = list(&v),
            "--dec" => a.dec = list(&v),
            "--in-ch" => a.in_ch = v.parse().unwrap(),
            "--w-sup" => a.w_sup = v.parse().unwrap(),
            "--w-res" => a.w_res = v.parse().unwrap(),
            "--w-pol" => a.w_pol = v.parse().unwrap(),
            "--clip" => a.clip = v.parse().unwrap(),
            "--train-dim" => a.train_dim = v.parse().unwrap(),
            "--max-log10" => a.max_log10 = v.parse().unwrap(),
            other => {
                if !real::KNOWN.contains(&other) {
                    panic!("unknown argument {other}")
                }
            }
        }
        i += 2;
    }
    if a.enc.len() != a.widths.len() {
        a.enc = vec![1; a.widths.len()];
    }
    if a.dec.len() != a.widths.len() {
        a.dec = vec![1; a.widths.len()];
    }
    a
}

fn load_or_make(dir: &Path, name: &str, count: usize, seed0: u64, cfg: &GenConfig) -> Vec<Case> {
    let p = dir.join(name);
    if let Ok(v) = dump::read_cases(&p) {
        if v.len() == count {
            return v;
        }
    }
    let t = Instant::now();
    let v: Vec<Case> = (0..count)
        .into_par_iter()
        .map(|i| generate(seed0 + i as u64, cfg).case)
        .collect();
    dump::write_cases(&p, &v).unwrap();
    println!(
        "generated {name}: {count} cases in {:.1}s",
        t.elapsed().as_secs_f32()
    );
    v
}

struct EvalSets {
    e32: Vec<Case>,
    e64: Vec<Case>,
    r1000: Vec<Case>,
}

fn eval_sets(dir: &PathBuf) -> EvalSets {
    std::fs::create_dir_all(dir).unwrap();
    let c32 = GenConfig::train([32, 32, 32]);
    let c64 = GenConfig::train([64, 64, 64]);
    let mut c1000 = GenConfig::train([32, 32, 32]);
    c1000.force_ratio = Some(1000.0);
    EvalSets {
        e32: load_or_make(dir, "eval32.bin", 160, 9_000_000, &c32),
        e64: load_or_make(dir, "eval64.bin", 16, 9_100_000, &c64),
        r1000: load_or_make(dir, "eval_r1000_32.bin", 100, 9_200_000, &c1000),
    }
}

fn short(rep: &EvalReport) -> String {
    let g = |n: &str| rep.rows.iter().find(|r| r.name == n).unwrap();
    let (net, n2, r16) = (g("net only"), g("net + 2 RBGS"), g("RBGS x16"));
    format!(
        "net {:.3e}/{:.3e} | net+2 {:.3e}/{:.3e} | rbgs16 {:.3e}/{:.3e} | win16 {:.0}% (mean/median residual)",
        net.res_mean, net.res_median, n2.res_mean, n2.res_median, r16.res_mean, r16.res_median, 100.0 * rep.win_net2_vs_rbgs16
    )
}

fn full_report(net: &Net, sets: &EvalSets) -> String {
    let mut s = String::new();
    s += &evaluate(net, &sets.e32).markdown("held-out 32^3 (training distribution)");
    s += "\n";
    s += &evaluate(net, &sets.e64).markdown("held-out 64^3 (net trained at 32^3)");
    s += "\n";
    s += &evaluate(net, &sets.r1000).markdown("held-out 32^3, density ratio fixed at 1000:1");
    s
}

fn main() {
    let a = parse();
    std::fs::create_dir_all(&a.out).unwrap();
    if let Some(r) = real::parse_extra() {
        return real::run(&a, &r);
    }
    let sets = eval_sets(&a.eval_dir);
    if let Some(p) = &a.eval_only {
        let net = Net::load(p).unwrap();
        println!("{}", full_report(&net, &sets));
        return;
    }
    let cfg = NetConfig::basic(a.widths.clone(), a.enc.clone(), a.dec.clone(), a.in_ch);
    let mut net = match &a.resume {
        Some(p) => Net::load(p).unwrap(),
        None => Net::new(cfg.clone(), a.seed),
    };
    println!(
        "config {:?}: {} params, {:.0} MAC/cell; steps {} batch {} lr {}->{}",
        net.cfg,
        param_count(&net.cfg),
        macs_per_cell(&net.cfg),
        a.steps,
        a.batch,
        a.lr,
        a.lr_min
    );
    let lc = LossCfg {
        w_sup: a.w_sup,
        w_res: a.w_res,
        w_pol: a.w_pol,
        polish_sweeps: 2,
        log: false,
    };
    let mut gen = GenConfig::train([a.train_dim; 3]);
    gen.max_log10_ratio = a.max_log10;
    let mut adam = Adam::new(net.theta.len());
    let mut chunk: Vec<Case> = Vec::new();
    let mut chunk_idx = 0u64;
    let mut best = f64::MAX;
    let mut log =
        capped_log::CappedLog::open(a.out.join("train_log.csv"), LOG_SEGMENT_BYTES).unwrap();
    writeln!(log, "# step,lr,loss,sup,res,pol,secs").unwrap();
    let t0 = Instant::now();
    let mut acc = (LossOut::default(), 0usize);
    for step in 0..a.steps {
        if step % a.steps_per_chunk == 0 {
            let t = Instant::now();
            let base = 1_000_000 + a.seed * 100_000_000 + chunk_idx * 10_000;
            chunk = (0..a.chunk)
                .into_par_iter()
                .map(|i| generate(base + i as u64, &gen).case)
                .collect();
            chunk_idx += 1;
            if chunk_idx <= 2 {
                println!(
                    "generated chunk of {} in {:.1}s",
                    a.chunk,
                    t.elapsed().as_secs_f32()
                );
            }
        }
        let lr = if step < a.warmup {
            a.lr * (step + 1) as f32 / a.warmup as f32
        } else {
            let p = (step - a.warmup) as f32 / (a.steps - a.warmup).max(1) as f32;
            a.lr_min + 0.5 * (a.lr - a.lr_min) * (1.0 + (std::f32::consts::PI * p).cos())
        };
        let start = (step % a.steps_per_chunk * a.batch) % chunk.len();
        let batch: Vec<&Case> = (0..a.batch)
            .map(|i| &chunk[(start + i) % chunk.len()])
            .collect();
        let nparams = net.theta.len();
        let (grad, lo) = batch
            .par_iter()
            .map(|c| {
                let mut g = vec![0.0f32; nparams];
                let l = loss_and_grad(&net, c, &lc, &mut g);
                (g, l)
            })
            .reduce(
                || (vec![0.0f32; nparams], LossOut::default()),
                |mut x, y| {
                    for (a, b) in x.0.iter_mut().zip(&y.0) {
                        *a += b;
                    }
                    x.1.total += y.1.total;
                    x.1.sup += y.1.sup;
                    x.1.res += y.1.res;
                    x.1.pol += y.1.pol;
                    x
                },
            );
        let inv = 1.0 / a.batch as f32;
        let mut grad = grad;
        for g in grad.iter_mut() {
            *g *= inv;
        }
        let gn = grad
            .iter()
            .map(|&g| (g as f64) * (g as f64))
            .sum::<f64>()
            .sqrt() as f32;
        if a.clip > 0.0 && gn > a.clip {
            let s = a.clip / gn;
            for g in grad.iter_mut() {
                *g *= s;
            }
        }
        adam.step(&mut net.theta, &grad, lr);
        let b = a.batch as f64;
        acc.0.total += lo.total / b;
        acc.0.sup += lo.sup / b;
        acc.0.res += lo.res / b;
        acc.0.pol += lo.pol / b;
        acc.1 += 1;
        if (step + 1) % 20 == 0 {
            let n = acc.1 as f64;
            let line = format!(
                "{},{:.3e},{:.4},{:.4},{:.4},{:.4},{:.0}",
                step + 1,
                lr,
                acc.0.total / n,
                acc.0.sup / n,
                acc.0.res / n,
                acc.0.pol / n,
                t0.elapsed().as_secs_f32()
            );
            println!("{line}  gnorm {gn:.2e}");
            writeln!(log, "{line}").unwrap();
            acc = (LossOut::default(), 0);
        }
        if (step + 1) % a.eval_every == 0 || step + 1 == a.steps {
            let rep = evaluate(&net, &sets.e32);
            println!("EVAL step {}: {}", step + 1, short(&rep));
            net.save(&a.out.join("latest.nfw")).unwrap();
            let metric = rep
                .rows
                .iter()
                .find(|r| r.name == "net + 2 RBGS")
                .unwrap()
                .res_median;
            if metric < best {
                best = metric;
                net.save(&a.out.join("best.nfw")).unwrap();
                println!("  new best (net+2 median residual {:.4e})", metric);
            }
        }
    }
    let best_net = Net::load(&a.out.join("best.nfw")).unwrap();
    let rep = full_report(&best_net, &sets);
    std::fs::write(a.out.join("final_report.md"), &rep).unwrap();
    println!("{rep}");
    println!("done in {:.0}s", t0.elapsed().as_secs_f32());
}
