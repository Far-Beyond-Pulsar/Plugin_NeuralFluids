//! (9) Dam-break front x(t) against the Ritter prediction (the `nf_liquid/tests/liquid.rs` measurement, series output).
use crate::*;
use nf_liquid::*;
use std::sync::Arc;

fn percentile_x(ps: &[[f32; 4]], q: f32) -> f32 {
    let mut xs: Vec<f32> = ps.iter().filter(|p| p[3] >= 0.0).map(|p| p[0]).collect();
    xs.sort_by(|a, b| a.partial_cmp(b).unwrap());
    xs[((xs.len() - 1) as f32 * q) as usize]
}

fn series(gpu: &Arc<Gpu>, dx: f32, h0: f32, w0: f32, dt: f32, t_end: f32, every: u32) -> (Vec<(f32, f32)>, usize) {
    let dims = [(4.0 / dx) as u32 / 8 * 8, (1.2 / dx) as u32 / 8 * 8, (0.4 / dx).max(16.0) as u32 / 8 * 8];
    let mut c = LiquidConfig::new(dims, dx);
    c.species = vec![LiquidSpecies::water()];
    c.capacity = dims[0] * dims[1] * dims[2] * 8;
    let mut s = LiquidSystem::new(gpu, c);
    let d = s.cfg.domain();
    s.seed_box([0.0; 3], [w0, h0, d[2]], 0, [0.0; 3]);
    let n = s.alive_count();
    let mut out = vec![(0.0, percentile_x(&s.read_particles(), 0.999))];
    let steps = (t_end / dt).round() as u32;
    for i in 1..=steps {
        s.step(dt);
        if i % every == 0 {
            out.push((s.time, percentile_x(&s.read_particles(), 0.999)));
        }
    }
    (out, n)
}

pub fn run(gpu: &Arc<Gpu>) {
    let mut csv = Csv::new("dambreak", gpu);
    let (h0, w0) = (0.6f32, 0.6f32);
    let ritter = 2.0 * (9.81 * h0).sqrt();
    csv.comment("dambreak_front: water column w0 = 0.6 m, h0 = 0.6 m at the left wall of a closed tank 4 m x 1.2 m x 0.4 m (free-slip walls), 8 particles per cell, 99.9th percentile of the particle x as the front, 1/60 s-ish steps of 0.005 s, front sampled every 2 steps up to t = 0.7 s.\nanalytic = Ritter front x0 + 2 sqrt(g h0) t (dry-bed dam break, shallow water; valid after the initial collapse, the real front starts at rest and accelerates). The fit row is the least-squares front speed over t 0.2..0.55 s like the test.");
    let _ = quiet(gpu, "dam");
    for (name, dx) in [("simulation dx 2.5 cm", 0.025f32), ("simulation dx 1.25 cm", 0.0125)] {
        let (s, n) = series(gpu, dx, h0, w0, 0.005, 0.7, 2);
        for (i, (t, x)) in s.iter().enumerate() {
            let var = format!("t{i}");
            csv.row("dambreak_front", name, &var, "t", *t as f64, "s");
            csv.row("dambreak_front", name, &var, "x_front", *x as f64, "m");
        }
        let fit: Vec<&(f32, f32)> = s.iter().filter(|(t, _)| *t >= 0.2 && *t <= 0.55).collect();
        let nn = fit.len() as f32;
        let (mt, mx) = (fit.iter().map(|p| p.0).sum::<f32>() / nn, fit.iter().map(|p| p.1).sum::<f32>() / nn);
        let slope = fit.iter().map(|p| (p.0 - mt) * (p.1 - mx)).sum::<f32>() / fit.iter().map(|p| (p.0 - mt).powi(2)).sum::<f32>();
        csv.row("dambreak_fit", name, "fit_0.2_0.55", "front_speed", slope as f64, "m/s");
        csv.row("dambreak_fit", name, "fit_0.2_0.55", "ratio_to_ritter", (slope / ritter) as f64, "");
        csv.row("dambreak_fit", name, "fit_0.2_0.55", "particles", n as f64, "");
        eprintln!("{name}: {n} particles, front speed {slope:.3} m/s = {:.3} of Ritter {ritter:.3}", slope / ritter);
    }
    for i in 0..=34 {
        let t = i as f32 * 0.02;
        let var = format!("t{i}");
        csv.row("dambreak_front", "analytic Ritter", &var, "t", t as f64, "s");
        csv.row("dambreak_front", "analytic Ritter", &var, "x_front", (w0 + ritter * t) as f64, "m");
    }
    csv.save();
}
