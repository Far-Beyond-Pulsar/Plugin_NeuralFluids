//! `cargo run --release -p nf_solver --example dump_scenes [scene-name]` -> sim/out/nf_solver/<scene>.png
use nf_solver::imgdump::*;
use nf_solver::scenes;
use std::path::PathBuf;

fn main() {
    let gpu = nf_core::Gpu::new().expect("no adapter");
    println!("adapter {}", gpu.adapter_name);
    let only = std::env::args().nth(1);
    let scale: u32 = std::env::var("NF_SCALE")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(1);
    let out = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../out/nf_solver");
    for (info, mut s) in scenes::all(&gpu, scale) {
        if only.as_deref().is_some_and(|o| o != info.name) {
            continue;
        }
        let d = s.cfg.dims.map(|x| x as usize);
        let steps = (info.duration / info.dt).round() as u32;
        let t0 = std::time::Instant::now();
        let mut rows = vec![];
        let mut maxsub = 0;
        for k in 1..=steps {
            s.step(info.dt);
            maxsub = maxsub.max(s.last_substeps);
            if k % (steps / 4).max(1) == 0 {
                let ax = if info.name == "pillars" { 1 } else { 2 };
                let idx = if ax == 1 {
                    (d[1] as f32 * 0.38) as usize
                } else {
                    d[2] / 2
                };
                let mut row = vec![
                    species_slice(&s, ax, idx, 1.0),
                    speed_slice(&s, ax, idx, info.vmax),
                ];
                if ax == 2 && info.name != "gas_pour" && info.name != "pillars" {
                    row.push(species_slice(&s, 0, d[0] / 2, 1.0));
                }
                rows.push(row);
                let st = s.proj.residual(&s.g);
                let tot = s.species_totals();
                println!(
                    "  {} t={:.2}s: max|div| {:.2e} (|D| {:.2e}), species totals {:?}, umax {:.2}",
                    info.name, s.time, st.max_div_after, st.max_d, tot, s.last_umax
                );
            }
        }
        s.gpu.sync();
        let wall = t0.elapsed().as_secs_f64();
        let path = out.join(format!("{}.png", info.name));
        save_rows(&path, &rows, 3).unwrap();
        println!("{}: dims {:?}, {} steps in {:.2} s wall ({:.1} ms/step incl. readbacks), max substeps {} -> {}", info.name, s.cfg.dims, steps, wall, wall * 1e3 / steps as f64, maxsub, path.display());
    }
}
