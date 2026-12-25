use nf_core::Gpu;
use nf_liquid::*;
use std::sync::{Arc, OnceLock};

static G: OnceLock<Option<Arc<Gpu>>> = OnceLock::new();
fn gpu() -> Option<Arc<Gpu>> {
    G.get_or_init(|| Gpu::new()).clone()
}

fn dam(gpu: &Arc<Gpu>, level: LiquidQuality) -> LiquidSystem {
    let mut c = LiquidConfig::new([64, 32, 32], 0.025).with_quality(level);
    c.capacity = 64 * 32 * 32 * 20;
    let mut s = LiquidSystem::new(gpu, c);
    let d = s.cfg.domain();
    s.seed_box([0.0; 3], [d[0] * 0.4, d[1] * 0.6, d[2]], 0, [0.0; 3]);
    s
}
fn med(mut v: Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

#[test]
fn every_liquid_level_runs_and_costs_what_it_says() {
    let Some(gpu) = gpu() else { return };
    let faithful = LiquidPreset::of(LiquidQuality::Faithful);
    let d = LiquidConfig::new([8, 8, 8], 0.1);
    assert_eq!(
        (
            faithful.particles_per_cell,
            faithful.flip_ratio,
            faithful.substeps
        ),
        (d.particles_per_cell, d.flip_ratio, d.substeps),
        "Faithful is the config default"
    );
    let mut counts = vec![];
    let mut ms = vec![];
    for l in LiquidQuality::ALL {
        let mut s = dam(&gpu, l);
        let n0 = s.alive_count();
        let mut t = vec![];
        for i in 0..90 {
            let m = s.step_timed(1.0 / 120.0);
            if i >= 50 {
                t.push(m);
            }
        }
        let ps = s.read_particles();
        let n1 = s.alive_count();
        let front = ps
            .iter()
            .filter(|p| p[3] >= 0.0)
            .map(|p| p[0])
            .fold(0.0f32, f32::max);
        let top = ps
            .iter()
            .filter(|p| p[3] >= 0.0)
            .map(|p| p[1])
            .fold(0.0f32, f32::max);
        let vol_drift = (s.volume_estimate()
            - n0 as f64 / s.cfg.particles_per_cell as f64 * s.cfg.dx.powi(3) as f64)
            .abs()
            / (n0 as f64 / s.cfg.particles_per_cell as f64 * s.cfg.dx.powi(3) as f64);
        println!("{:9} ppc {:2} flip {:.2} sub {:?}: {n0} particles, step {:.3} ms, front {front:.3} m, top {top:.3} m, volume drift {vol_drift:.3}", l.name(), s.cfg.particles_per_cell, s.cfg.flip_ratio, s.cfg.substeps, med(t.clone()));
        assert_eq!(n0, n1, "{l:?} lost particles");
        assert!(front > 0.5 && front < 1.6, "{l:?} front {front}");
        let bound = match l {
            LiquidQuality::Fastest | LiquidQuality::Fast => 0.35,
            _ => 0.1,
        };
        assert!(vol_drift < bound, "{l:?} volume drift {vol_drift}");
        counts.push(n0 as f64);
        ms.push(med(t));
    }
    // particle counts follow particles_per_cell (4 : 4 : 8 : 8 : 16)
    assert!(
        (counts[0] / counts[3] - 0.5).abs() < 0.05 && (counts[4] / counts[3] - 2.0).abs() < 0.1,
        "{counts:?}"
    );
    if gpu.timestamps {
        assert!(
            ms[0] < ms[3] && ms[3] < ms[4],
            "cost must rise with the level: {ms:?}"
        );
    }
}

#[test]
fn particle_blend_is_the_midpoint_and_extrapolation_follows_velocity() {
    let Some(gpu) = gpu() else { return };
    let mut s = dam(&gpu, LiquidQuality::Faithful);
    for _ in 0..30 {
        s.step(1.0 / 120.0);
    }
    let slots = s.particle_slots();
    let mut pb = ParticleBlend::new(&gpu, s.capacity());
    pb.capture_now(s.particle_buffer());
    s.step(1.0 / 120.0);
    let prev: Vec<[f32; 4]> = gpu.read(pb.previous(), s.capacity() as usize);
    let cur = s.read_particles();
    let vel = s.read_velocities();
    let mut enc = gpu.device.create_command_encoder(&Default::default());
    pb.blend(
        &mut enc,
        s.particle_buffer(),
        &s.vel,
        0.5,
        1.0 / 120.0,
        BlendMode::Lerp,
    );
    gpu.queue.submit([enc.finish()]);
    let out: Vec<[f32; 4]> = gpu.read(&pb_out(&pb), s.capacity() as usize);
    let (mut worst, mut moved) = (0.0f32, 0usize);
    for i in 0..slots as usize {
        if cur[i][3] >= 0.0 && prev[i][3] >= 0.0 {
            for k in 0..3 {
                worst = worst.max((out[i][k] - 0.5 * (prev[i][k] + cur[i][k])).abs());
            }
            if (cur[i][0] - prev[i][0]).abs() > 1e-5 {
                moved += 1;
            }
        }
    }
    println!(
        "particle blend t=0.5: {moved} moving particles, max deviation from the midpoint {worst:e}"
    );
    assert!(moved > 1000 && worst < 1e-6);
    let mut enc = gpu.device.create_command_encoder(&Default::default());
    pb.blend(
        &mut enc,
        s.particle_buffer(),
        &s.vel,
        0.5,
        1.0 / 120.0,
        BlendMode::Extrapolate,
    );
    gpu.queue.submit([enc.finish()]);
    let out: Vec<[f32; 4]> = gpu.read(&pb_out(&pb), s.capacity() as usize);
    let mut worst = 0.0f32;
    for i in 0..slots as usize {
        if cur[i][3] >= 0.0 {
            for k in 0..3 {
                worst = worst.max((out[i][k] - (cur[i][k] + vel[i][k] * 0.5 / 120.0)).abs());
            }
        }
    }
    assert!(worst < 1e-6, "{worst}");
}

fn pb_out(pb: &ParticleBlend) -> wgpu::Buffer {
    pb.output().clone()
}
