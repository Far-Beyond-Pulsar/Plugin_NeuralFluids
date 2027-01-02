//! `cargo run --release -p nf_solver --example dump_cases` : projection cases from the gas scenes at several
//! times and two sizes each -> `sim/out/dumps/gas_<scene>_<WxHxD>_s<step>.nfpc` and `sim/out/dumps/MANIFEST_gas.txt`.
//! No crops: every case is a whole domain at its native size (q_prev = the warm start the solver had,
//! q_ref = Exact solve to 1e-6).

#![expect(clippy::disallowed_methods)]

use nf_solver::casedump::*;
use nf_solver::*;
use std::io::Write;
use std::path::PathBuf;

type Build = fn(&std::sync::Arc<nf_core::Gpu>, [u32; 3]) -> FluidSystem;

fn main() {
    let gpu = nf_core::Gpu::new().expect("no adapter");
    let out = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../out/dumps");
    std::fs::create_dir_all(&out).unwrap();
    // (name, builder, dt, steps, [small dims, big dims])
    let scenes: Vec<(&str, Build, f32, u32, [[u32; 3]; 2])> = vec![
        (
            "smoke_plume",
            scenes::smoke_plume,
            0.02,
            200,
            [[32, 64, 32], [64, 64, 64]],
        ),
        (
            "hot_plume",
            scenes::hot_plume,
            0.02,
            200,
            [[32, 64, 32], [64, 64, 64]],
        ),
        (
            "rayleigh_taylor",
            scenes::rayleigh_taylor,
            0.005,
            240,
            [[32, 64, 32], [64, 64, 64]],
        ),
        (
            "gas_pour",
            scenes::gas_pour,
            0.02,
            200,
            [[64, 48, 16], [96, 64, 16]],
        ),
        (
            "vortex_ring",
            scenes::vortex_ring,
            0.02,
            150,
            [[32, 48, 32], [64, 64, 64]],
        ),
        (
            "pillars",
            scenes::pillars,
            0.02,
            150,
            [[64, 32, 32], [96, 32, 32]],
        ),
    ];
    let ncase = [30u32, 14];
    // NF_DUMP_ONLY=<scene> regenerates one scene and appends to the manifest instead of rewriting everything
    let only = std::env::var("NF_DUMP_ONLY").ok();
    let mut manifest = if only.is_some() {
        std::fs::OpenOptions::new()
            .append(true)
            .open(out.join("MANIFEST_gas.txt"))
            .unwrap()
    } else {
        std::fs::File::create(out.join("MANIFEST_gas.txt")).unwrap()
    };
    if only.is_none() {
        writeln!(manifest, "{MANIFEST_HEADER}").unwrap();
    }
    let mut total = 0u64;
    for (name, build, dt, steps, sizes) in scenes {
        if only.as_deref().is_some_and(|o| o != name) {
            continue;
        }
        for (si, dims) in sizes.iter().enumerate() {
            let mut s = build(&gpu, *dims);
            s.proj.exact_iters = 120;
            let k = ncase[si];
            // capture steps spread over the run, first at step 3 (step 1 has a zero warm start)
            let at: Vec<u32> = (0..k).map(|i| 3 + (i * (steps - 3)) / k.max(1)).collect();
            for step in 1..=steps {
                if at.contains(&step) {
                    let file = format!(
                        "gas_{name}_{}x{}x{}_s{step}.nfpc",
                        dims[0], dims[1], dims[2]
                    );
                    s.step_capturing(dt, &out.join(&file), true).unwrap();
                    let c = nf_neural::dump::read_case(&mut std::io::BufReader::new(
                        std::fs::File::open(out.join(&file)).unwrap(),
                    ))
                    .unwrap();
                    total += std::fs::metadata(out.join(&file)).unwrap().len();
                    writeln!(
                        manifest,
                        "{}",
                        manifest_line(&file, "gas", name, step as u64, s.time, &c)
                    )
                    .unwrap();
                } else {
                    s.step(dt);
                }
            }
            println!(
                "{name} {dims:?}: {k} cases, total {:.1} MB",
                total as f64 / 1e6
            );
        }
    }
}
