//! `upres_train_pairs --r 2 --mode 0 --hidden 16,16 --steps 6000 --out nf_upres/weights/p2_h16x2.nfw [--data out/upres_pairs]`
use nf_neural::net::Adam;
use nf_neural::rng::Rng;
use nf_upres::data::*;
use nf_upres::model::*;
use nf_upres::train::*;
use std::time::Instant;

fn arg<T: std::str::FromStr>(name: &str, default: T) -> T {
    let a: Vec<String> = std::env::args().collect();
    a.iter().position(|x| x == name).and_then(|i| a.get(i + 1)).and_then(|s| s.parse().ok()).unwrap_or(default)
}

fn main() {
    let r: usize = arg("--r", 2);
    let mode: u32 = arg("--mode", 0);
    let hidden: Vec<usize> = arg("--hidden", "16,16".to_string()).split(',').filter(|s| !s.is_empty()).map(|s| s.parse().unwrap()).collect();
    let cfg = Config { r, hidden, vel: !std::env::args().any(|x| x == "--novel") };
    let steps: usize = arg("--steps", 6000);
    let batch: usize = arg("--batch", 8);
    let crop: usize = arg("--crop", if r == 2 { 32 } else { 20 });
    let lr0: f32 = arg("--lr", 2e-3);
    let lambda: f32 = arg("--lambda", 0.5);
    let seed: u64 = arg("--seed", 1);
    let out: String = arg("--out", format!("nf_upres/weights/p{r}.nfw"));
    let dir: String = arg("--data", "out/upres_pairs".to_string());
    let tag = std::path::Path::new(&out).file_stem().unwrap().to_string_lossy().to_string();
    println!("config {:?}: {} params, {} MAC/coarse cell, {:.0} MAC/fine voxel; pairs r={r} mode={mode}", cfg, cfg.params(), cfg.macs_per_coarse(), cfg.macs_per_fine());
    let t0 = Instant::now();
    let (mut train, mut val) = (vec![], vec![]);
    for f in list_pair_files(std::path::Path::new(&dir), r, mode) {
        let s = PairData::read(&f).unwrap();
        if is_validation(s.seed) { val.push(s) } else { train.push(s) }
    }
    println!("loaded {} train / {} val scenes in {:.1}s", train.len(), val.len(), t0.elapsed().as_secs_f32());
    let mut vrng = Rng::new(777);
    let vsamples: Vec<Sample> = (0..48)
        .map(|_| {
            let sc = &val[vrng.below(val.len())];
            make_pair_sample(sc, &sc.frames[vrng.below(sc.frames.len())], &cfg, crop, &mut vrng, false)
        })
        .collect();
    let mut model = Model::new(cfg.clone(), seed);
    let zero = model.clone();
    let bl = vsamples.iter().map(|s| loss_and_grad(&zero, s, lambda, 0.0, None)).sum::<f64>() / vsamples.len() as f64;
    println!("validation loss of the cubic baseline (shifted): {bl:.5}");
    let mut adam = Adam::new(model.theta.len());
    let mut rng = Rng::new(seed * 1000 + 17);
    let mut best = (f64::MAX, model.clone(), 0usize);
    let mut csv = String::from("step,train_loss,val_loss,baseline_val_loss,lr\n");
    let (mut run, mut cnt) = (0.0f64, 0);
    for step in 1..=steps {
        let samples: Vec<Sample> = (0..batch)
            .map(|_| {
                let sc = &train[rng.below(train.len())];
                make_pair_sample(sc, &sc.frames[rng.below(sc.frames.len())], &cfg, crop, &mut rng, true)
            })
            .collect();
        let (l, mut g) = batch_grad(&model, &samples, lambda, 0.0);
        let gn = g.iter().map(|v| v * v).sum::<f32>().sqrt();
        if gn > 5.0 {
            g.iter_mut().for_each(|v| *v *= 5.0 / gn);
        }
        let prog = step as f32 / steps as f32;
        let lr = lr0 * (0.02 + 0.98 * 0.5 * (1.0 + (std::f32::consts::PI * prog).cos())) * (step as f32 / 50.0).min(1.0);
        adam.step(&mut model.theta, &g, lr);
        run += l;
        cnt += 1;
        if step % 100 == 0 || step == steps {
            let vl = vsamples.iter().map(|s| loss_and_grad(&model, s, lambda, 0.0, None)).sum::<f64>() / vsamples.len() as f64;
            println!("step {step:5} train {:.5} val {vl:.5} (baseline {bl:.5}) lr {lr:.2e} t {:.0}s", run / cnt as f64, t0.elapsed().as_secs_f32());
            csv += &format!("{step},{:.6},{vl:.6},{bl:.6},{lr:.3e}\n", run / cnt as f64);
            run = 0.0;
            cnt = 0;
            if vl < best.0 {
                best = (vl, model.clone(), step);
            }
        }
    }
    println!("best val loss {:.5} at step {} (baseline {bl:.5})", best.0, best.2);
    best.1.save(std::path::Path::new(&out)).unwrap();
    std::fs::create_dir_all("out/nf_upres").unwrap();
    std::fs::write(format!("out/nf_upres/curve_{tag}.csv"), csv).unwrap();
    println!("saved {out}");
}
