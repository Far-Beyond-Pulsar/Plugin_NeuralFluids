//! Real-state mode of the trainer: `--dumps sim/out/dumps` mixes dumped solver states with synthetic cases,
//! holds out whole scenes, and trains a *correction* net (`--delta 1`, residual input channel).
use super::*;
use nf_neural::net::{normalize_mode, NetConfig};

pub const KNOWN: [&str; 13] = [
    "--dumps",
    "--real-frac",
    "--holdout",
    "--delta",
    "--ks",
    "--down-conv",
    "--log",
    "--polish",
    "--syn-log10",
    "--p-zero",
    "--warm-noise-max",
    "--r-weights",
    "--eval-only-real",
];

pub struct RealArgs {
    dumps: PathBuf,
    real_frac: f32,
    holdout: Vec<String>,
    delta: bool,
    ks: Option<Vec<usize>>,
    down_conv: bool,
    log: bool,
    polish: usize,
    syn_log10: f32,
    p_zero: f32,
    warm_noise_max: f32,
    w: [f32; 3],
    eval_only_real: Option<PathBuf>,
}

pub fn parse_extra() -> Option<RealArgs> {
    let argv: Vec<String> = std::env::args().skip(1).collect();
    let mut r = RealArgs {
        dumps: PathBuf::new(),
        real_frac: 0.7,
        holdout: vec!["liquid/water_honey_pour".into(), "gas/vortex_ring".into()],
        delta: true,
        ks: None,
        down_conv: false,
        log: true,
        polish: 1,
        syn_log10: 0.5,
        p_zero: 0.1,
        warm_noise_max: 0.3,
        w: [0.3, 0.3, 1.0],
        eval_only_real: None,
    };
    let mut have = false;
    let mut i = 0;
    while i < argv.len() {
        let v = argv.get(i + 1).cloned().unwrap_or_default();
        match argv[i].as_str() {
            "--dumps" => {
                r.dumps = PathBuf::from(v);
                have = true;
            }
            "--real-frac" => r.real_frac = v.parse().unwrap(),
            "--holdout" => r.holdout = v.split(',').map(|s| s.to_string()).collect(),
            "--delta" => r.delta = v != "0",
            "--ks" => r.ks = Some(list(&v)),
            "--down-conv" => r.down_conv = v != "0",
            "--log" => r.log = v != "0",
            "--polish" => r.polish = v.parse().unwrap(),
            "--syn-log10" => r.syn_log10 = v.parse().unwrap(),
            "--p-zero" => r.p_zero = v.parse().unwrap(),
            "--warm-noise-max" => r.warm_noise_max = v.parse().unwrap(),
            "--r-weights" => {
                let p: Vec<f32> = v.split(',').map(|s| s.parse().unwrap()).collect();
                r.w = [p[0], p[1], p[2]];
            }
            "--eval-only-real" => r.eval_only_real = Some(PathBuf::from(v)),
            _ => {}
        }
        i += 2;
    }
    have.then_some(r)
}

struct Real {
    train: Vec<Case>,
    val: Vec<Case>,
    held: Vec<(String, Vec<Case>)>,
}

fn load(r: &RealArgs) -> Real {
    let man = std::fs::read_to_string(r.dumps.join("MANIFEST.txt")).unwrap();
    let mut files: Vec<(String, String, usize)> = vec![]; // file, group, index in group
    let mut count: std::collections::HashMap<String, usize> = Default::default();
    for line in man.lines().skip(1) {
        let f: Vec<&str> = line.split('\t').collect();
        if f.len() < 4 {
            continue;
        }
        let key = format!("{}/{}", f[1], f[2]);
        let c = count.entry(format!("{key}/{}", f[3])).or_insert(0);
        files.push((f[0].to_string(), key, *c));
        *c += 1;
    }
    let t = Instant::now();
    let cases: Vec<(String, usize, Case)> = files
        .par_iter()
        .map(|(f, k, i)| {
            let mut rd = std::io::BufReader::new(std::fs::File::open(r.dumps.join(f)).unwrap());
            (k.clone(), *i, dump::read_case(&mut rd).unwrap())
        })
        .collect();
    let mut out = Real {
        train: vec![],
        val: vec![],
        held: r.holdout.iter().map(|h| (h.clone(), vec![])).collect(),
    };
    for (k, i, c) in cases {
        if let Some(h) = out.held.iter_mut().find(|(h, _)| *h == k) {
            h.1.push(c);
        } else if i % 10 == 5 {
            out.val.push(c);
        } else {
            out.train.push(c);
        }
    }
    println!(
        "loaded dumps in {:.1}s: train {} val {} held-out {}",
        t.elapsed().as_secs_f32(),
        out.train.len(),
        out.val.len(),
        out.held
            .iter()
            .map(|(h, v)| format!("{h}={}", v.len()))
            .collect::<Vec<_>>()
            .join(" ")
    );
    out
}

fn row<'a>(rep: &'a EvalReport, n: &str) -> &'a nf_neural::eval::Row {
    rep.rows.iter().find(|r| r.name == n).unwrap()
}

fn short(rep: &EvalReport) -> String {
    let f = |n: &str| {
        let r = row(rep, n);
        format!("{:.2e}/{:.2e}", r.res_median, r.div_median)
    };
    format!(
        "warm {} | net {} | net+1 {} | net+2 {} | RBGS2 {} | V(2,2)x1 {} (median res/div)",
        f("warm start q_prev"),
        f("net only"),
        f("net + 1 RBGS"),
        f("net + 2 RBGS"),
        f("RBGS x2"),
        f("V(2,2) x1 (stationary)")
    )
}

fn subset(v: &[Case], every: usize) -> Vec<Case> {
    v.iter().step_by(every).cloned().collect()
}

pub fn run(a: &Args, r: &RealArgs) {
    let data = load(r);
    let mut cfg = NetConfig::basic(a.widths.clone(), a.enc.clone(), a.dec.clone(), 11);
    cfg.delta = r.delta;
    cfg.down_conv = r.down_conv;
    if let Some(ks) = &r.ks {
        cfg.ks = ks.clone();
    }
    if let Some(p) = &r.eval_only_real {
        let net = Net::load(p).unwrap();
        let mut s = format!(
            "net {:?}: {:.0} MAC/cell\n\n",
            net.cfg,
            macs_per_cell(&net.cfg)
        );
        s += &evaluate(&net, &data.val)
            .markdown("validation (training scenes, every 10th state held out)");
        for (h, v) in &data.held {
            s += "\n";
            s += &evaluate(&net, v).markdown(&format!("held-out scene {h}"));
        }
        println!("{s}");
        return;
    }
    let mut net = match &a.resume {
        Some(p) => Net::load(p).unwrap(),
        None => Net::new(cfg.clone(), a.seed),
    };
    println!(
        "real mode, config {:?}: {} params, {:.0} MAC/cell; steps {} batch {} lr {}->{} real_frac {}",
        net.cfg,
        param_count(&net.cfg),
        macs_per_cell(&net.cfg),
        a.steps,
        a.batch,
        a.lr,
        a.lr_min,
        r.real_frac
    );
    let lc = LossCfg {
        w_sup: r.w[0],
        w_res: r.w[1],
        w_pol: r.w[2],
        polish_sweeps: r.polish,
        log: r.log,
    };
    let mut gen = GenConfig::train([32, 32, 32]);
    gen.max_log10_ratio = r.syn_log10;
    gen.p_zero_warm = r.p_zero;
    gen.warm_alpha = (0.6, 1.1);
    gen.warm_noise = (0.02, r.warm_noise_max);
    let val = data.val.clone();
    let held_eval: Vec<(String, Vec<Case>)> = data
        .held
        .iter()
        .map(|(h, v)| (h.clone(), subset(v, 3)))
        .collect();
    let mut adam = Adam::new(net.theta.len());
    let mut syn: Vec<Case> = Vec::new();
    let mut chunk_idx = 0u64;
    let mut best = f64::MAX;
    let mut log =
        capped_log::CappedLog::open(a.out.join("train_log.csv"), LOG_SEGMENT_BYTES).unwrap();
    writeln!(log, "# step,lr,loss,sup,res,pol,secs").unwrap();
    let t0 = Instant::now();
    let mut acc = (LossOut::default(), 0usize);
    let mut rng = nf_neural::rng::Rng::new(a.seed * 7919 + 13);
    for step in 0..a.steps {
        if step % a.steps_per_chunk == 0 {
            let base = 1_000_000 + a.seed * 100_000_000 + chunk_idx * 10_000;
            syn = (0..a.chunk)
                .into_par_iter()
                .map(|i| generate(base + i as u64, &gen).case)
                .collect();
            chunk_idx += 1;
        }
        let lr = if step < a.warmup {
            a.lr * (step + 1) as f32 / a.warmup as f32
        } else {
            let p = (step - a.warmup) as f32 / (a.steps - a.warmup).max(1) as f32;
            a.lr_min + 0.5 * (a.lr - a.lr_min) * (1.0 + (std::f32::consts::PI * p).cos())
        };
        let batch: Vec<&Case> = (0..a.batch)
            .map(|_| {
                if rng.chance(r.real_frac) {
                    &data.train[rng.below(data.train.len())]
                } else {
                    &syn[rng.below(syn.len())]
                }
            })
            .collect();
        let nparams = net.theta.len();
        let (mut grad, lo) = batch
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
            let rv = evaluate(&net, &val);
            println!("EVAL step {} VAL: {}", step + 1, short(&rv));
            for (h, v) in &held_eval {
                println!(
                    "EVAL step {} HELD {h}: {}",
                    step + 1,
                    short(&evaluate(&net, v))
                );
            }
            net.save(&a.out.join("latest.nfw")).unwrap();
            let metric = row(&rv, "net + 1 RBGS").res_median;
            if metric < best {
                best = metric;
                net.save(&a.out.join("best.nfw")).unwrap();
                println!(
                    "  new best (val median residual of net+1 RBGS {:.4e})",
                    metric
                );
            }
        }
    }
    let best_net = Net::load(&a.out.join("best.nfw")).unwrap();
    let mut s = format!(
        "net {:?}: {:.0} MAC/cell, {} params\n\n",
        best_net.cfg,
        macs_per_cell(&best_net.cfg),
        param_count(&best_net.cfg)
    );
    s += &evaluate(&best_net, &data.val)
        .markdown("validation (training scenes, every 10th state held out)");
    for (h, v) in &data.held {
        s += "\n";
        s += &evaluate(&best_net, v).markdown(&format!("held-out scene {h}"));
    }
    std::fs::write(a.out.join("final_report.md"), &s).unwrap();
    println!("{s}");
    println!("done in {:.0}s", t0.elapsed().as_secs_f32());
    let _ = normalize_mode;
}
