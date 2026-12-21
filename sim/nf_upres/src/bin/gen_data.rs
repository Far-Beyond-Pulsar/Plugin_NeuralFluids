//! Generate the 128^3 training scenes: `upres_gen_data [out_dir] [family_filter] [frames_per_scene]`
use nf_core::Gpu;
use nf_upres::data::*;
use nf_upres::resample::n_of;
use nf_upres::scenegen::*;

fn main() {
    let out = std::env::args().nth(1).unwrap_or("out/upres_data".into());
    let only: Option<u32> = std::env::args().nth(2).and_then(|s| s.parse().ok());
    let nframes: usize = std::env::args().nth(3).and_then(|s| s.parse().ok()).unwrap_or(12);
    std::fs::create_dir_all(&out).unwrap();
    let gpu = Gpu::new().expect("gpu");
    println!("adapter {}", gpu.adapter_name);
    let n = 128usize;
    let mut total_bytes = 0u64;
    for family in 0..6u32 {
        if only.map_or(false, |f| f != family) {
            continue;
        }
        for seed in 0..COUNTS[family as usize] {
            let path = std::path::Path::new(&out).join(format!("{}_{:02}.nfd", FAMILIES[family as usize], seed));
            if path.exists() {
                total_bytes += std::fs::metadata(&path).unwrap().len();
                continue;
            }
            let t0 = std::time::Instant::now();
            let mut sc = build(&gpu, family, seed);
            let span = sc.steps - sc.first_frame_step;
            let want: Vec<u32> = (0..nframes as u32).map(|k| sc.first_frame_step + span * (k + 1) / nframes as u32 - 1).collect();
            let mut frames = vec![];
            let mut solid = vec![];
            for s in 0..sc.steps {
                sc.sys.step(sc.dt);
                if want.contains(&s) {
                    if solid.is_empty() {
                        solid = sc.sys.read_labels().iter().map(|&l| (l == 2) as u8).collect::<Vec<u8>>();
                    }
                    let dens: Vec<f32> = sc.sys.read_species().iter().map(|c| c[0]).collect();
                    let [u, v, w] = sc.sys.read_velocity();
                    let cv = centre_velocity(&u, &v, &w, [n; 3]);
                    let mut vel = vec![];
                    for a in 0..3 {
                        vel.extend(nf_upres::resample::box_down(&cv[a], [n; 3], 2));
                    }
                    assert!(dens.iter().all(|v| v.is_finite()), "NaN in {path:?}");
                    frames.push(Frame { time: sc.sys.time, dens: quant_dens(&dens), vel: quant_vel(&vel) });
                }
            }
            let occ: f64 = frames.last().map_or(0.0, |f| f.dens.iter().filter(|&&v| v > 650).count() as f64 / n_of([n; 3]) as f64);
            let sd = SceneData { n, vn: n / 2, family, seed, solid, frames };
            sd.write(&path).unwrap();
            let sz = std::fs::metadata(&path).unwrap().len();
            total_bytes += sz;
            println!("{} frames={} occupancy(last, >1%)={:.3} {:.1}s {:.0} MB (total {:.2} GB)", path.display(), sd.frames.len(), occ, t0.elapsed().as_secs_f32(), sz as f64 / 1e6, total_bytes as f64 / 1e9);
        }
    }
    println!("total {:.2} GB", total_bytes as f64 / 1e9);
}
