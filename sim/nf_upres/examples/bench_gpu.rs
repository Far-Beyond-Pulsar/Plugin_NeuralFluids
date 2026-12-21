//! `bench_gpu <weights.nfw> [coarse_side]`: GPU time of one upscale (submit + sync averages; the GPU is shared).
use nf_core::Gpu;
use nf_neural::rng::Rng;
use nf_upres::Upscaler;
use std::time::Instant;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let gpu = Gpu::new().unwrap();
    let up = Upscaler::from_file(&gpu, &a[1]).unwrap();
    let cfg = &up.model.cfg;
    let side: u32 = a.get(2).and_then(|s| s.parse().ok()).unwrap_or(128 / cfg.r as u32);
    let dims = [side; 3];
    let n = (side * side * side) as usize;
    let mut rng = Rng::new(1);
    let c: Vec<f32> = (0..n).map(|_| rng.f32() * 0.3).collect();
    let cb = gpu.storage("c", (n * 4) as u64);
    gpu.upload(&cb, &c);
    let fd = up.fine_dims(dims);
    let out = gpu.storage("o", (fd[0] * fd[1] * fd[2] * 4) as u64);
    let vb = gpu.storage("v", (3 * n * 4) as u64);
    let stages: u32 = std::env::var("STAGES").ok().and_then(|s| s.parse().ok()).unwrap_or(7);
    let run = |reps: usize| -> f64 {
        let t = Instant::now();
        for _ in 0..reps {
            let mut enc = gpu.device.create_command_encoder(&Default::default());
            up.encode_stages(&gpu, &mut enc, &cb, dims, None, if cfg.vel { Some(&vb) } else { None }, &out, stages);
            gpu.queue.submit([enc.finish()]);
        }
        gpu.sync();
        t.elapsed().as_secs_f64() * 1000.0 / reps as f64
    };
    run(10);
    let mut v: Vec<f64> = (0..9).map(|_| run(40)).collect();
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    // single submit + sync (latency)
    let mut lat: Vec<f64> = (0..15).map(|_| run(1)).collect();
    lat.sort_by(|a, b| a.partial_cmp(b).unwrap());
    println!(
        "{} r={} hidden={:?} vel={}: {}^3 -> {}^3: throughput {:.3} ms (median of 9 x 40 back-to-back submits; min {:.3}, max {:.3}), single submit+sync latency median {:.3} ms; {:.0} MAC/fine voxel = {:.2} GMAC per upscale",
        a[1], cfg.r, cfg.hidden, cfg.vel, side, fd[0], v[4], v[0], v[8], lat[7], cfg.macs_per_fine(), cfg.macs_per_fine() * (fd[0] * fd[1] * fd[2]) as f64 / 1e9
    );
    let flops = cfg.macs_per_fine() * (fd[0] * fd[1] * fd[2]) as f64 * 2.0 / (v[4] * 1e-3) / 1e12;
    println!("effective conv rate {flops:.2} TFLOP/s (conv MACs only)");
}
