use nf_core::Gpu;
use nf_neural::rng::Rng;
use nf_upres::model::*;
use nf_upres::resample::*;
use nf_upres::Upscaler;

fn random_model(cfg: Config, seed: u64) -> Model {
    let mut m = Model::new(cfg, seed);
    let mut rng = Rng::new(seed + 99);
    for v in m.theta.iter_mut() {
        *v += rng.normal() * 0.08;
    }
    m
}

static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn case(cfg: Config, cd: [usize; 3], seed: u64, with_solid: bool) -> (f32, f64) {
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner()); // one device at a time
    let gpu = Gpu::new().expect("gpu");
    let r = cfg.r;
    let m = random_model(cfg.clone(), seed);
    let mut rng = Rng::new(seed);
    let n = n_of(cd);
    let fd = [cd[0] * r, cd[1] * r, cd[2] * r];
    let fine_solid: Vec<u8> = (0..n_of(fd)).map(|i| (with_solid && (i / 3 % 11 == 0) && rng.chance(0.5)) as u8).collect();
    let sf: Vec<f32> = fine_solid.iter().map(|&s| s as f32).collect();
    let solid_c = if with_solid { box_down(&sf, fd, r) } else { vec![0.0; n] };
    let c: Vec<f32> = (0..n).map(|_| if rng.chance(0.4) { 0.0 } else { rng.f32() }).collect();
    let vel: Vec<f32> = (0..3 * n).map(|_| rng.range(-2.0, 2.0)).collect();
    let cpu = m.upscale(&c, cd, &solid_c, if cfg.vel { Some(&vel) } else { None }, if with_solid { Some(&fine_solid) } else { None });

    let up = Upscaler::new(&gpu, &m);
    let cb = gpu.storage("c", (n * 4) as u64);
    gpu.upload(&cb, &c);
    let vb = gpu.storage("v", (3 * n * 4) as u64);
    gpu.upload(&vb, &vel);
    let sb = gpu.storage("s", (fine_solid.len() * 4) as u64);
    let s32: Vec<u32> = fine_solid.iter().map(|&s| s as u32).collect();
    gpu.upload(&sb, &s32);
    let out = gpu.storage("o", (n_of(fd) * 4) as u64);
    up.upscale_into(&gpu, &cb, [cd[0] as u32, cd[1] as u32, cd[2] as u32], if with_solid { Some(&sb) } else { None }, if cfg.vel { Some(&vb) } else { None }, &out);
    let g: Vec<f32> = gpu.read(&out, n_of(fd));
    let scale = cpu.iter().fold(0.0f32, |a, &b| a.max(b.abs())).max(1e-6);
    let diff = cpu.iter().zip(&g).fold(0.0f32, |a, (x, y)| a.max((x - y).abs()));
    let (cons, _) = conservation_error(&g, &c, cd, r);
    println!("r={r} vel={} solid={with_solid}: max|cpu-gpu| {diff:.3e} (max value {scale:.3}, rel {:.3e}), GPU conservation max err {cons:.2e}", cfg.vel, diff / scale);
    (diff / scale, cons as f64)
}

#[test]
fn gpu_matches_cpu_r2() {
    let (rel, cons) = case(Config { r: 2, hidden: vec![8, 8], vel: false }, [17, 12, 21], 1, false);
    assert!(rel < 1e-4 && cons < 1e-5);
}
#[test]
fn gpu_matches_cpu_r2_solid_vel() {
    let (rel, cons) = case(Config { r: 2, hidden: vec![12, 16], vel: true }, [14, 13, 9], 2, true);
    assert!(rel < 1e-4 && cons < 1e-5);
}
#[test]
fn gpu_matches_cpu_r4() {
    let (rel, cons) = case(Config { r: 4, hidden: vec![16, 16], vel: false }, [9, 10, 11], 3, false);
    assert!(rel < 1e-4 && cons < 1e-5);
}
#[test]
fn gpu_matches_cpu_r4_solid() {
    let (rel, cons) = case(Config { r: 4, hidden: vec![8], vel: false }, [8, 8, 8], 4, true);
    assert!(rel < 1e-4 && cons < 1e-5);
}

#[test]
fn blend_is_linear() {
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let gpu = Gpu::new().expect("gpu");
    let m = random_model(Config { r: 2, hidden: vec![4], vel: false }, 5);
    let up = Upscaler::new(&gpu, &m);
    let n = 70_000usize;
    let a: Vec<f32> = (0..n).map(|i| (i % 17) as f32 / 17.0).collect();
    let b: Vec<f32> = (0..n).map(|i| (i % 5) as f32 / 5.0).collect();
    let (ba, bb) = (gpu.storage("a", (n * 4) as u64), gpu.storage("b", (n * 4) as u64));
    gpu.upload(&ba, &a);
    gpu.upload(&bb, &b);
    let o = up.blend(&gpu, &ba, &bb, 0.3, n as u32);
    let g: Vec<f32> = gpu.read(&o, n);
    let worst = (0..n).map(|i| (g[i] - (a[i] + (b[i] - a[i]) * 0.3)).abs()).fold(0.0f32, f32::max);
    assert!(worst < 1e-6, "{worst}");
}
