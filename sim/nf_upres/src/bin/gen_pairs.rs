//! Round-2 data: `upres_gen_pairs [out_dir] [family|all] [frames]`
//! For every scene: run the coarse simulation (64^3 and 32^3) freely, run the 128^3 simulation of the same scene nudged
//! toward the coarse state every step, save (coarse density, coarse velocity, nudged fine density) at the old data's steps.
use nf_core::Gpu;
use nf_upres::data::*;
use nf_upres::nudge::*;
use nf_upres::resample::*;
use nf_upres::scenegen::*;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let out = a.get(1).cloned().unwrap_or("out/upres_pairs".into());
    let only: Option<u32> = a.get(2).and_then(|s| s.parse().ok());
    let nframes: u32 = a.get(3).and_then(|s| s.parse().ok()).unwrap_or(10);
    let alpha: f32 = std::env::var("NUDGE_ALPHA").ok().and_then(|s| s.parse().ok()).unwrap_or(0.3);
    std::fs::create_dir_all(&out).unwrap();
    let gpu = Gpu::new().expect("gpu");
    println!("adapter {}  alpha {alpha}", gpu.adapter_name);
    let n = 128usize;
    let mut total = 0u64;
    for family in 0..6u32 {
        if only.map_or(false, |f| f != family) {
            continue;
        }
        for seed in 0..COUNTS[family as usize] {
            for (r, mode) in [(2usize, 0u32), (4, 0), (2, 1)] {
                let path = std::path::Path::new(&out).join(format!("{}_{:02}_r{r}_m{mode}.nfp", FAMILIES[family as usize], seed));
                if path.exists() {
                    total += std::fs::metadata(&path).unwrap().len();
                    continue;
                }
                let t0 = std::time::Instant::now();
                let nc = n / r;
                let mut hi = build_n(&gpu, family, seed, n as u32);
                let mut co = build_n(&gpu, family, seed, nc as u32);
                let nm = if mode == 0 { NudgeMode::Both } else { NudgeMode::VelocityOnly };
                let nudger = Nudger::new(&gpu, &hi.sys, &co.sys, alpha, alpha, nm);
                let span = hi.steps - hi.first_frame_step;
                let want: Vec<u32> = (0..nframes).map(|k| hi.first_frame_step + span * (k + 1) / nframes - 1).collect();
                let mut frames = vec![];
                let mut solid = vec![];
                for s in 0..hi.steps {
                    co.sys.step(co.dt);
                    hi.sys.step(hi.dt);
                    nudger.apply();
                    if want.contains(&s) {
                        if solid.is_empty() {
                            solid = hi.sys.read_labels().iter().map(|&l| (l == 2) as u8).collect::<Vec<u8>>();
                        }
                        let hd: Vec<f32> = hi.sys.read_species().iter().map(|c| c[0]).collect();
                        let cd: Vec<f32> = co.sys.read_species().iter().map(|c| c[0]).collect();
                        let [u, v, w] = co.sys.read_velocity();
                        let cv = centre_velocity(&u, &v, &w, [nc; 3]);
                        assert!(hd.iter().all(|v| v.is_finite()) && cd.iter().all(|v| v.is_finite()), "NaN in {path:?}");
                        frames.push(PairFrame { time: hi.sys.time, c_dens: quant_dens(&cd), c_vel: quant_vel(&cv.concat()), hi: quant_dens(&hd) });
                    }
                }
                let pd = PairData { r, nc, n, family, seed, mode, solid, frames };
                pd.write(&path).unwrap();
                let sz = std::fs::metadata(&path).unwrap().len();
                total += sz;
                // how far the nudged field sits from the coarse one (box mean vs coarse)
                let f = pd.frames.last().unwrap();
                let hb = box_down(&dequant_dens(&f.hi), [n; 3], r);
                let cc = dequant_dens(&f.c_dens);
                let l1 = hb.iter().zip(&cc).map(|(a, b)| (a - b).abs() as f64).sum::<f64>() / hb.len() as f64;
                println!("{} {:.1}s {:.0} MB (total {:.2} GB) |box(hi)-coarse| L1 {:.2e}", path.display(), t0.elapsed().as_secs_f32(), sz as f64 / 1e6, total as f64 / 1e9, l1);
            }
        }
    }
    println!("total {:.2} GB", total as f64 / 1e9);
}
