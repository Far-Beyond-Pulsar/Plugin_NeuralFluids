//! (10) Upscaler error vs GPU cost. Cost: measured here (one upscale to 128^3 output, GPU timestamps, 400 runs after warm-up).
//! Error: the held-out L1 tables of `nf_upres/RESULTS.md` (not re-evaluated here: that needs the datasets), as the ratio to
//! cubic + conservation on the same frames (cubic = 1).
use crate::*;
use nf_core::GpuTimer;
use nf_neural::rng::Rng;
use nf_upres::Upscaler;
use std::sync::Arc;

/// (series, label, weights file, L1 ratio to cubic+conserve over all held-out frames, ratio excluding wind_pillars or NaN, source line)
const NETS: &[(&str, &str, &str, f64, f64, &str)] = &[
    // round 1 (trained on box-filtered truth), RESULTS.md "Variants, NET vs cubic + conserve" table
    ("2x, round 1 (64 to 128)", "h8", "r2_h8x2.nfw", 1.0 - 0.423, 1.0 - 0.044, "round 1 variants table"),
    ("2x, round 1 (64 to 128)", "h8 + velocity", "r2_h8x2_vel.nfw", 1.0 - 0.450, 1.0 - 0.071, "round 1 variants table"),
    ("2x, round 1 (64 to 128)", "h16 (shipped)", "up2x.nfw", 1.0 - 0.492, 1.0 - 0.148, "round 1 variants table"),
    ("2x, round 1 (64 to 128)", "h24", "r2_h24x2.nfw", 1.0 - 0.469, 1.0 - 0.106, "round 1 variants table"),
    ("4x, round 1 (32 to 128)", "h8", "r4_h8x2.nfw", 1.0 - 0.184, 1.0 + 0.117, "round 1 variants table"),
    ("4x, round 1 (32 to 128)", "h16 (shipped)", "up4x.nfw", 1.0 - 0.340, 1.0 - 0.070, "round 1 variants table"),
    // round 2 (real coarse frames, nudged targets), RESULTS.md round-2 table "NET vs cubic+conserve ... all"
    ("2x, round 2 (64 to 128)", "h16, density + velocity nudge", "p2_h16x2_m0.nfw", 1.0 - 0.125, f64::NAN, "round 2 table"),
    ("2x, round 2 (64 to 128)", "h16, velocity-only nudge", "p2_h16x2_m1.nfw", 1.0 - 0.059, f64::NAN, "round 2 table, on m1 pairs"),
    ("4x, round 2 (32 to 128)", "h16, density + velocity nudge", "p4_h16x2_m0.nfw", 1.0 - 0.128, f64::NAN, "round 2 table"),
];

fn time_up(gpu: &Arc<Gpu>, up: &Upscaler, stages: u32, reps: usize) -> Vec<f64> {
    let cfg = &up.model.cfg;
    let side = 128 / cfg.r as u32;
    let dims = [side; 3];
    let n = (side * side * side) as usize;
    let mut rng = Rng::new(1);
    let c: Vec<f32> = (0..n).map(|_| rng.f32() * 0.3).collect();
    let cb = gpu.storage("c", (n * 4) as u64);
    gpu.upload(&cb, &c);
    let fd = up.fine_dims(dims);
    let out = gpu.storage("o", (fd[0] * fd[1] * fd[2] * 4) as u64);
    let vb = gpu.storage("v", (3 * n * 4) as u64);
    let vel = if cfg.vel { Some(&vb) } else { None };
    for _ in 0..100 {
        let mut enc = gpu.device.create_command_encoder(&Default::default());
        up.encode_stages(gpu, &mut enc, &cb, dims, None, vel, &out, stages);
        gpu.queue.submit([enc.finish()]);
    }
    gpu.sync();
    let mut timer = GpuTimer::new(gpu, 2);
    let mut v = vec![];
    for _ in 0..reps {
        timer.reset();
        let mut enc = gpu.device.create_command_encoder(&Default::default());
        timer.mark(&mut enc);
        up.encode_stages(gpu, &mut enc, &cb, dims, None, vel, &out, stages);
        timer.mark(&mut enc);
        timer.resolve(&mut enc);
        gpu.queue.submit([enc.finish()]);
        if let Some(t) = timer.read(gpu).first() {
            v.push(*t);
        }
    }
    v
}

pub fn run(gpu: &Arc<Gpu>) {
    let mut csv = Csv::new("upscaler_pareto", gpu);
    csv.comment("upscaler_pareto: ms = GPU time of one upscale to a 128^3 fine field (64^3 input for 2x, 32^3 for 4x), prep + convs + finalize in one compute pass, timestamps, 400 runs after 100 warm-up, 3 rounds alternating the nets, averaged.\nerror = L1 against the fine truth relative to cubic + conservation on the same held-out frames (cubic = 1, lower is better): all frames (dominated by wind_pillars, where the net gains 60-90 %); error_excl_wind = without wind_pillars (round 1 only). Values are copied from nf_upres/RESULTS.md (not re-evaluated here), round 2 compares with its own cubic baseline on nudged pairs.\ncubic rows: the interpolation + conservation passes alone (prep + finalize, no convolutions): the cost of the baseline.");
    let dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../nf_upres/weights");
    let (ub, _) = quiet(gpu, "upres");
    let ups: Vec<Upscaler> = NETS.iter().map(|n| Upscaler::from_file(gpu, dir.join(n.2)).unwrap_or_else(|e| panic!("{}: {e}", n.2))).collect();
    let mut rounds: Vec<Vec<Stats>> = vec![vec![]; NETS.len()];
    let mut cub: Vec<Vec<Stats>> = vec![vec![]; 2];
    for _ in 0..3 {
        for (i, u) in ups.iter().enumerate() {
            rounds[i].push(stats(&time_up(gpu, u, 7, 400)));
        }
        // cubic baseline: stages prep + finalize of the shipped net of each scale
        cub[0].push(stats(&time_up(gpu, &ups[2], 5, 400)));
        cub[1].push(stats(&time_up(gpu, &ups[5], 5, 400)));
    }
    let ua = gpu_util(3);
    for (i, n) in NETS.iter().enumerate() {
        let st = average_rounds(&rounds[i]);
        let var = n.1;
        csv.row("upscaler_pareto", n.0, var, "ms_median", st.median, "ms");
        csv.row("upscaler_pareto", n.0, var, "ms_min", st.min, "ms");
        csv.row("upscaler_pareto", n.0, var, "ms_max", st.max, "ms");
        csv.row("upscaler_pareto", n.0, var, "ms_p95", st.p95, "ms");
        csv.row("upscaler_pareto", n.0, var, "error", n.3, "L1 relative to cubic + conserve (all frames)");
        csv.row("upscaler_pareto", n.0, var, "error_excl_wind", n.4, "L1 relative to cubic + conserve (without wind_pillars)");
        csv.row("upscaler_pareto", n.0, var, "macs_per_fine_voxel", up_macs(&ups[i]), "MAC");
        csv.util("upscaler_pareto", n.0, var, ub, ua);
        eprintln!("{:26} {:34} {:6.3} ms (min {:.3} max {:.3})  L1 x cubic {:.3} (excl wind {:.3})", n.0, n.1, st.median, st.min, st.max, n.3, n.4);
    }
    for (k, scene) in ["2x, round 1 (64 to 128)", "4x, round 1 (32 to 128)"].iter().enumerate() {
        let st = average_rounds(&cub[k]);
        csv.row("upscaler_pareto", scene, "cubic + conserve", "ms_median", st.median, "ms");
        csv.row("upscaler_pareto", scene, "cubic + conserve", "ms_min", st.min, "ms");
        csv.row("upscaler_pareto", scene, "cubic + conserve", "ms_max", st.max, "ms");
        csv.row("upscaler_pareto", scene, "cubic + conserve", "error", 1.0, "L1 relative to cubic + conserve (all frames)");
        csv.row("upscaler_pareto", scene, "cubic + conserve", "error_excl_wind", 1.0, "L1 relative to cubic + conserve (without wind_pillars)");
        eprintln!("{scene:26} cubic + conserve {:6.3} ms", st.median);
    }
    csv.save();
}

fn up_macs(u: &Upscaler) -> f64 {
    u.model.cfg.macs_per_fine()
}
