//! Randomised scene builders on top of `nf_solver` for the training data. Every scene is a 128^3 cube.
use nf_core::Gpu;
use nf_neural::rng::Rng;
use nf_solver::*;
use std::sync::Arc;

pub struct SceneSpec {
    pub sys: FluidSystem,
    pub dt: f32,
    /// total steps and the first step from which frames are taken
    pub steps: u32,
    pub first_frame_step: u32,
}

fn mg() -> ProjectionKind {
    ProjectionKind::Multigrid { vcycles: 2, pre: 2, post: 2 }
}

fn noise_velocity(rng: &mut Rng, amp: f32) -> impl Fn([f32; 3]) -> [f32; 3] {
    // a few random plane waves per component (projection removes their divergence on the first step)
    let modes: Vec<([f32; 3], [f32; 3], f32)> = (0..8)
        .map(|_| {
            let k = [rng.range(2.0, 14.0), rng.range(2.0, 14.0), rng.range(2.0, 14.0)];
            let a = [rng.normal(), rng.normal(), rng.normal()];
            (k, a, rng.range(0.0, 6.28))
        })
        .collect();
    move |p: [f32; 3]| {
        let mut o = [0.0f32; 3];
        for (k, a, ph) in &modes {
            let s = (k[0] * p[0] + k[1] * p[1] + k[2] * p[2] + ph).sin();
            for i in 0..3 {
                o[i] += amp * a[i] * s / 3.0;
            }
        }
        o
    }
}

fn random_colliders(rng: &mut Rng, w: f32, n: usize, y_lo: f32, y_hi: f32) -> Vec<Collider> {
    (0..n)
        .map(|_| {
            let c = [rng.range(0.3 * w, 0.7 * w), rng.range(y_lo, y_hi), rng.range(0.3 * w, 0.7 * w)];
            match rng.below(3) {
                0 => Collider::fixed(Shape::Sphere { center: c, radius: rng.range(0.12, 0.3) }),
                1 => Collider::fixed(Shape::Box { center: c, half: [rng.range(0.1, 0.3), rng.range(0.05, 0.2), rng.range(0.1, 0.3)] }),
                _ => {
                    let d = [rng.range(-0.3, 0.3), rng.range(-0.1, 0.1), rng.range(-0.3, 0.3)];
                    Collider::fixed(Shape::Capsule { a: c, b: [c[0] + d[0], c[1] + d[1], c[2] + d[2]], radius: rng.range(0.06, 0.14) })
                }
            }
        })
        .collect()
}

pub fn plume(gpu: &Arc<Gpu>, seed: u32, hot: bool) -> SceneSpec {
    plume_n(gpu, seed, hot, 128)
}

/// The same scene (same seed, same metres) on an `n^3` grid: `n = 64` or `32` is the "coarse simulation" of the 128 one.
pub fn plume_n(gpu: &Arc<Gpu>, seed: u32, hot: bool, n: u32) -> SceneSpec {
    let mut rng = Rng::new(0x51ed_0000 + seed as u64 * 7919 + hot as u64 * 131);
    let w = 2.0f32;
    let mut c = FluidConfig::new([n; 3], w / n as f32);
    c.ambient_density = 1.2;
    let mut sp = Species::new("smoke", if hot { rng.range(0.15, 0.5) } else { rng.range(0.55, 1.05) });
    sp.extinction = 6.0;
    sp.dissipation = if hot { rng.range(0.1, 0.4) } else { rng.range(0.0, 0.3) };
    c.species = vec![sp];
    c.boundaries = Boundaries { open_lo: [true, false, true], open_hi: [true, true, true] };
    let ne = 1 + rng.below(3);
    c.emitters = (0..ne)
        .map(|_| {
            let ctr = [rng.range(0.55, 1.45), rng.range(0.12, 0.3), rng.range(0.55, 1.45)];
            let shape = if rng.chance(0.65) {
                Shape::Sphere { center: ctr, radius: rng.range(0.08, 0.25) }
            } else {
                Shape::Box { center: ctr, half: [rng.range(0.06, 0.25), rng.range(0.04, 0.12), rng.range(0.06, 0.25)] }
            };
            let lat = rng.range(-0.25, 0.25);
            Emitter {
                shape,
                species: Some(0),
                fraction: if rng.chance(0.5) { 1.0 } else { rng.range(0.5, 1.0) },
                rate: rng.range(6.0, 30.0),
                velocity: if hot && rng.chance(0.5) { None } else { Some([lat, rng.range(0.2, 1.2), rng.range(-0.25, 0.25)]) },
            }
        })
        .collect();
    let nc = rng.below(3);
    c.colliders = random_colliders(&mut rng, w, nc, 0.8, 1.3);
    c.vorticity = rng.range(0.0, 1.6);
    c.viscosity_iters = if rng.chance(0.25) { 4 } else { 0 };
    c.projection = mg();
    let amp = rng.range(0.0, 0.2);
    let nv = noise_velocity(&mut rng, amp);
    let sys = FluidSystem::new(gpu, c);
    if amp > 0.0 {
        sys.set_velocity(nv);
    }
    SceneSpec { sys, dt: 0.02, steps: 260, first_frame_step: 80 }
}

pub fn vortex_ring(gpu: &Arc<Gpu>, seed: u32, n: u32) -> SceneSpec {
    let mut rng = Rng::new(0x71c9_0000 + seed as u64 * 6007);
    
    let w = 2.0f32;
    let mut c = FluidConfig::new([n; 3], w / n as f32);
    c.gravity = [0.0; 3];
    c.ambient_density = 1.0;
    let mut sm = Species::new("smoke", 1.0);
    sm.extinction = 6.0;
    sm.dissipation = rng.range(0.0, 0.15);
    c.species = vec![sm];
    c.boundaries = Boundaries::all_open();
    c.vorticity = rng.range(0.0, 0.5);
    c.projection = mg();
    let dx = c.dx;
    let sys = FluidSystem::new(gpu, c);
    let nr = 1 + rng.below(2);
    struct Ring {
        ctr: [f32; 3],
        a: f32,
        u0: f32,
        dir: [f32; 3],
        ph: [f32; 3],
        wob: f32,
    }
    let rings: Vec<Ring> = (0..nr)
        .map(|i| {
            let dirv = [rng.range(-0.3, 0.3), 1.0, rng.range(-0.3, 0.3)];
            let l = (dirv[0] * dirv[0] + 1.0 + dirv[2] * dirv[2]).sqrt();
            Ring {
                ctr: [rng.range(0.8, 1.2), 0.45 + 0.45 * i as f32, rng.range(0.8, 1.2)],
                a: rng.range(0.18, 0.34),
                u0: rng.range(0.6, 1.6),
                dir: [dirv[0] / l, dirv[1] / l, dirv[2] / l],
                ph: [rng.range(0.0, 6.28), rng.range(0.0, 6.28), rng.range(0.0, 6.28)],
                wob: rng.range(0.0, 0.25),
            }
        })
        .collect();
    sys.set_velocity(|p| {
        let mut out = [0.0f32; 3];
        for g in &rings {
            let r = [p[0] - g.ctr[0], p[1] - g.ctr[1], p[2] - g.ctr[2]];
            let z = r[0] * g.dir[0] + r[1] * g.dir[1] + r[2] * g.dir[2];
            let perp = [r[0] - z * g.dir[0], r[1] - z * g.dir[1], r[2] - z * g.dir[2]];
            let rho = (perp[0] * perp[0] + perp[1] * perp[1] + perp[2] * perp[2]).sqrt().max(1e-6);
            let sn = (rho * rho + z * z).sqrt();
            let a = g.a;
            let (uz, ur) = if sn < a {
                (1.5 * g.u0 / (a * a) * (a * a - 2.0 * rho * rho - z * z) + g.u0, 1.5 * g.u0 / (a * a) * rho * z)
            } else {
                (g.u0 * a.powi(3) / sn.powi(3) - 1.5 * g.u0 * a.powi(3) * rho * rho / sn.powi(5), 1.5 * g.u0 * a.powi(3) * rho * z / sn.powi(5))
            };
            for i in 0..3 {
                out[i] += uz * g.dir[i] + ur * perp[i] / rho;
            }
        }
        out
    });
    let cs: Vec<[f32; 4]> = (0..sys.n_cells())
        .map(|i| {
            let (x, y, z) = (i % n as usize, (i / n as usize) % n as usize, i / (n * n) as usize);
            let p = [(x as f32 + 0.5) * dx, (y as f32 + 0.5) * dx, (z as f32 + 0.5) * dx];
            let mut v = 0.0f32;
            for g in &rings {
                let q = [p[0] - g.ctr[0], p[1] - g.ctr[1], p[2] - g.ctr[2]];
                let ang = (q[0] * 9.0 + g.ph[0]).sin() + (q[1] * 11.0 + g.ph[1]).sin() + (q[2] * 7.0 + g.ph[2]).sin();
                let rr = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2]).sqrt() * (1.0 + g.wob * ang / 3.0);
                v = v.max(((g.a - rr) / dx + 0.5).clamp(0.0, 1.0));
            }
            [v, 0.0, 0.0, 0.0]
        })
        .collect();
    sys.upload_species(&cs);
    SceneSpec { sys, dt: 0.02, steps: 180, first_frame_step: 50 }
}

pub fn wind_pillars(gpu: &Arc<Gpu>, seed: u32, n: u32) -> SceneSpec {
    let mut rng = Rng::new(0x9a11_0000 + seed as u64 * 4421);
    
    let w = 4.0f32;
    let mut c = FluidConfig::new([n; 3], w / n as f32);
    c.gravity = [0.0; 3];
    let mut sm = Species::new("smoke", 1.0);
    sm.extinction = 6.0;
    sm.dissipation = rng.range(0.0, 0.1);
    c.species = vec![sm];
    c.boundaries = Boundaries { open_lo: [true, false, false], open_hi: [true, false, false] };
    let wind = rng.range(1.5, 3.0);
    let mut e = vec![Emitter { shape: Shape::Box { center: [0.1, w * 0.5, w * 0.5], half: [0.12, w * 0.5, w * 0.5] }, species: None, fraction: 0.0, rate: 40.0, velocity: Some([wind, 0.0, 0.0]) }];
    let stripes = 3 + rng.below(4);
    for k in 0..stripes {
        let cy = w * (0.12 + 0.76 * (k as f32 + rng.range(0.0, 0.8)) / stripes as f32);
        e.push(Emitter {
            shape: Shape::Box { center: [0.1, cy, w * 0.5], half: [0.1, w * rng.range(0.012, 0.03), w * 0.5] },
            species: Some(0),
            fraction: 1.0,
            rate: 40.0,
            velocity: None,
        });
    }
    c.emitters = e;
    let mut col = vec![];
    let np = 3 + rng.below(4);
    for _ in 0..np {
        let sh = if rng.chance(0.6) {
            Shape::Box { center: [rng.range(1.0, 3.2), w * 0.5, rng.range(0.4, 3.6)], half: [rng.range(0.15, 0.3), w, rng.range(0.15, 0.3)] }
        } else {
            Shape::Capsule { a: [rng.range(1.0, 3.2), 0.0, rng.range(0.4, 3.6)], b: [0.0, w, 0.0], radius: 0.2 }
        };
        let sh = match sh {
            Shape::Capsule { a, radius, .. } => Shape::Capsule { a, b: [a[0], w, a[2]], radius },
            s => s,
        };
        col.push(Collider::fixed(sh));
    }
    c.colliders = col;
    c.vorticity = rng.range(0.0, 0.5);
    c.projection = mg();
    let sys = FluidSystem::new(gpu, c);
    SceneSpec { sys, dt: 0.02, steps: 200, first_frame_step: 70 }
}

pub fn rayleigh_taylor(gpu: &Arc<Gpu>, seed: u32, n: u32) -> SceneSpec {
    let mut rng = Rng::new(0x44aa_0000 + seed as u64 * 3571);
    
    let w = 1.0f32;
    let mut c = FluidConfig::new([n; 3], w / n as f32);
    let mut heavy = Species::new("dense", rng.range(2.0, 4.0));
    heavy.extinction = 4.0;
    c.species = vec![heavy];
    c.projection = mg();
    let dx = c.dx;
    let sys = FluidSystem::new(gpu, c);
    let modes: Vec<(f32, f32, f32, f32)> = (0..6).map(|_| (rng.range(1.0, 5.0).round(), rng.range(0.0, 4.0).round(), rng.range(0.003, 0.012), rng.range(0.0, 6.28))).collect();
    let cs: Vec<[f32; 4]> = (0..sys.n_cells())
        .map(|i| {
            let (x, y, z) = (i % n as usize, (i / n as usize) % n as usize, i / (n * n) as usize);
            let (px, pz) = ((x as f32 + 0.5) * dx, (z as f32 + 0.5) * dx);
            let tau = 2.0 * std::f32::consts::PI;
            let mut h = 0.5 * w;
            for (kx, kz, a, ph) in &modes {
                h += a * (tau * (kx * px + kz * pz) / w + ph).cos();
            }
            [(((y as f32 + 1.0) * dx - h) / dx).clamp(0.0, 1.0), 0.0, 0.0, 0.0]
        })
        .collect();
    sys.upload_species(&cs);
    SceneSpec { sys, dt: 0.005, steps: 260, first_frame_step: 130 }
}

pub fn gas_pour(gpu: &Arc<Gpu>, seed: u32, n: u32) -> SceneSpec {
    let mut rng = Rng::new(0x6b0b_0000 + seed as u64 * 2903);
    
    let w = 3.0f32;
    let mut c = FluidConfig::new([n; 3], w / n as f32);
    c.ambient_density = 1.2;
    let mut gas = Species::new("heavy gas", rng.range(2.0, 4.0));
    gas.extinction = 5.0;
    gas.dissipation = rng.range(0.0, 0.1);
    c.species = vec![gas];
    c.boundaries = Boundaries::open_top();
    let cz = rng.range(1.2, 1.8);
    c.emitters = vec![Emitter {
        shape: Shape::Box { center: [0.35, 2.2, cz], half: [0.2, 0.1, rng.range(0.2, 0.5)] },
        species: Some(0),
        fraction: 1.0,
        rate: rng.range(8.0, 20.0),
        velocity: Some([rng.range(0.2, 0.8), 0.0, rng.range(-0.2, 0.2)]),
    }];
    let mut col = vec![Collider::fixed(Shape::Box { center: [0.4, 1.9, cz], half: [0.4, 0.05, 0.8] })];
    for _ in 0..(2 + rng.below(3)) {
        let hy = rng.range(0.2, 0.8);
        col.push(Collider::fixed(Shape::Box { center: [rng.range(1.0, 2.6), hy, rng.range(0.8, 2.2)], half: [rng.range(0.15, 0.4), hy, rng.range(0.15, 0.45)] }));
    }
    c.colliders = col;
    c.vorticity = rng.range(0.0, 0.5);
    c.projection = mg();
    let sys = FluidSystem::new(gpu, c);
    SceneSpec { sys, dt: 0.02, steps: 220, first_frame_step: 70 }
}

/// Scenes per family (indices `seed` 0..count): the validation split is `seed % 5 == 4`.
pub const COUNTS: [u32; 6] = [26, 18, 14, 16, 8, 8];

pub fn build(gpu: &Arc<Gpu>, family: u32, seed: u32) -> SceneSpec {
    build_n(gpu, family, seed, 128)
}

/// The same scene (same seed, same metres) on an `n^3` grid.
pub fn build_n(gpu: &Arc<Gpu>, family: u32, seed: u32, n: u32) -> SceneSpec {
    match family {
        0 => plume_n(gpu, seed, false, n),
        1 => plume_n(gpu, seed, true, n),
        2 => vortex_ring(gpu, seed, n),
        3 => wind_pillars(gpu, seed, n),
        4 => rayleigh_taylor(gpu, seed, n),
        _ => gas_pour(gpu, seed, n),
    }
}
