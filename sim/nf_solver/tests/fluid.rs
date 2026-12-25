mod common;
use common::*;
use nf_solver::*;

fn heavy_light(dims: [u32; 3], dx: f32) -> FluidConfig {
    let mut c = FluidConfig::new(dims, dx);
    c.species = vec![Species::new("heavy", 3.0)];
    c
}

#[test]
fn hydrostatic_rest() {
    let Some(gpu) = gpu() else { return };
    for (name, kind) in [
        ("Exact", ProjectionKind::Exact),
        (
            "MG 2xV(2,2)",
            ProjectionKind::Multigrid {
                vcycles: 2,
                pre: 2,
                post: 2,
            },
        ),
    ] {
        let dims = [16u32, 32, 16];
        let dx = 1.0 / 16.0;
        let mut cfg = heavy_light(dims, dx);
        cfg.projection = kind;
        let mut s = FluidSystem::with_pipes(&gpu, &pipes().unwrap(), cfg);
        // heavy layer fills the bottom half exactly (interface on a cell face)
        let c: Vec<[f32; 4]> = (0..s.n_cells())
            .map(|i| {
                if (i / 16) % 32 < 16 {
                    [1.0, 0.0, 0.0, 0.0]
                } else {
                    [0.0; 4]
                }
            })
            .collect();
        s.upload_species(&c);
        let mut worst = 0.0f32;
        for _ in 0..50 {
            s.step(0.01);
        }
        let [u, v, w] = s.read_velocity();
        for a in [&u, &v, &w] {
            worst = a.iter().fold(worst, |m, x| m.max(x.abs()));
        }
        let h = dims[1] as f32 * dx;
        let scale = (9.81f32 * h).sqrt();
        println!("hydrostatic rest ({name}): max|u| = {worst:.3e} m/s, sqrt(g H) = {scale:.3}, ratio {:.3e}", worst / scale);
        assert!(worst / scale < 1e-3, "{name}: {}", worst / scale);
        // and the layer did not move
        let c2 = s.read_species();
        let drift = c
            .iter()
            .zip(&c2)
            .map(|(a, b)| (a[0] - b[0]).abs())
            .fold(0.0, f32::max);
        println!("  max change of the species fraction {drift:.3e}");
        assert!(drift < 1e-3);
    }
}

fn swirl(p: [f32; 3]) -> [f32; 3] {
    // divergence-free: two counter-rotating cells from a stream function, plus a z-swirl
    let (x, y, z) = (
        p[0] * std::f32::consts::PI,
        p[1] * std::f32::consts::PI,
        p[2] * std::f32::consts::PI,
    );
    [
        1.5 * x.sin() * y.cos() * z.cos(),
        -0.75 * x.cos() * y.sin() * z.cos(),
        -0.75 * x.cos() * y.cos() * z.sin(),
    ]
}

#[test]
fn species_mass_conservation_closed_box() {
    let Some(gpu) = gpu() else { return };
    let dims = [32u32, 32, 32];
    let dx = 1.0 / 32.0;
    for (name, scheme, fix) in [
        (
            "MacCormack+limiter+mass fix",
            AdvectionScheme::MacCormack,
            true,
        ),
        (
            "MacCormack+limiter, NO mass fix",
            AdvectionScheme::MacCormack,
            false,
        ),
        (
            "semi-Lagrangian+mass fix",
            AdvectionScheme::SemiLagrangian,
            true,
        ),
        (
            "semi-Lagrangian, NO mass fix",
            AdvectionScheme::SemiLagrangian,
            false,
        ),
    ] {
        let mut cfg = FluidConfig::new(dims, dx);
        let mut sp = Species::new("dye", 1.0); // same density as the ambient: pure passive transport
        sp.extinction = 1.0;
        cfg.species = vec![sp];
        cfg.gravity = [0.0; 3];
        cfg.conserve_mass = fix;
        cfg.species_scheme = scheme;
        cfg.velocity_scheme = scheme;
        cfg.projection = ProjectionKind::Exact;
        let mut s = FluidSystem::with_pipes(&gpu, &pipes().unwrap(), cfg);
        let c: Vec<[f32; 4]> = (0..s.n_cells())
            .map(|i| {
                let (x, y, z) = (i % 32, (i / 32) % 32, i / 1024);
                let r = (((x as f32 - 11.0).powi(2)
                    + (y as f32 - 16.0).powi(2)
                    + (z as f32 - 16.0).powi(2)) as f32)
                    .sqrt();
                [(1.0 - (r - 6.0) / 2.0).clamp(0.0, 1.0), 0.0, 0.0, 0.0]
            })
            .collect();
        s.upload_species(&c);
        s.set_velocity(swirl);
        let m0 = s.species_totals()[0];
        let mut maxd = 0.0f64;
        for k in 0..100 {
            s.step(0.02);
            if k % 10 == 9 {
                maxd = maxd.max(((s.species_totals()[0] - m0) / m0).abs());
            }
        }
        let cc = s.read_species();
        let (mn, mx) = cc
            .iter()
            .fold((1e9f32, -1e9f32), |(a, b), v| (a.min(v[0]), b.max(v[0])));
        let drift = ((s.species_totals()[0] - m0) / m0).abs();
        println!("mass ({name}): m0 {m0:.3}, final drift {drift:.3e}, max drift over run {maxd:.3e}, range [{mn:.3e}, {mx:.4}], substeps last {}", s.last_substeps);
        if scheme == AdvectionScheme::MacCormack && fix {
            assert!(drift < 1e-3, "{drift}");
        }
        assert!(
            mn >= -1e-6 && mx <= 1.0 + 1e-5,
            "limiter/clamp violated: {mn} {mx}"
        );
    }
}

fn rt_amplitude(c: &[[f32; 4]], dims: [u32; 3], dx: f32) -> f32 {
    let (nx, ny, nz) = (dims[0] as usize, dims[1] as usize, dims[2] as usize);
    let h_tot = ny as f32 * dx;
    let k = 2.0 * std::f32::consts::PI / (nx as f32 * dx);
    let mut hs = vec![0.0f32; nx];
    for x in 0..nx {
        let mut s = 0.0;
        for z in 0..nz {
            for y in 0..ny {
                s += c[x + nx * (y + ny * z)][0] * dx;
            }
        }
        hs[x] = h_tot - s / nz as f32; // interface height of the column (heavy fluid on top)
    }
    let mean = hs.iter().sum::<f32>() / nx as f32;
    (0..nx)
        .map(|x| (hs[x] - mean) * (k * (x as f32 + 0.5) * dx).cos())
        .sum::<f32>()
        * 2.0
        / nx as f32
}

#[test]
fn rayleigh_taylor_growth_rate() {
    let Some(gpu) = gpu() else { return };
    // quasi-2D box W=1 m, H=2 m, thin in z; dense (rho 3) over ambient (rho 1): A = 0.5; single mode k = 2 pi / W
    let dims = [32u32, 64, 4];
    let dx = 1.0 / 32.0;
    let (g, a_t) = (9.81f32, 0.5f32);
    let k = 2.0 * std::f32::consts::PI;
    let sigma = (a_t * g * k).sqrt();
    let a0 = 0.01f32;
    let mut res = vec![];
    for (name, kind) in [
        ("Exact", ProjectionKind::Exact),
        (
            "MG 2xV(2,2)",
            ProjectionKind::Multigrid {
                vcycles: 2,
                pre: 2,
                post: 2,
            },
        ),
    ] {
        let mut cfg = heavy_light(dims, dx);
        cfg.projection = kind;
        let mut s = FluidSystem::with_pipes(&gpu, &pipes().unwrap(), cfg);
        let c: Vec<[f32; 4]> = (0..s.n_cells())
            .map(|i| {
                let (x, y) = (i % 32, (i / 32) % 64);
                let h = 1.0 + a0 * (k * (x as f32 + 0.5) * dx).cos();
                let y1 = (y as f32 + 1.0) * dx;
                [((y1 - h) / dx).clamp(0.0, 1.0), 0.0, 0.0, 0.0]
            })
            .collect();
        s.upload_species(&c);
        let amp0 = rt_amplitude(&c, dims, dx);
        let dt = 0.005;
        let mut out = vec![];
        for step in 1..=100 {
            s.step(dt);
            if step % 20 == 0 {
                let t = step as f32 * dt;
                let a = rt_amplitude(&s.read_species(), dims, dx).abs();
                let sm = (a / amp0.abs()).max(1.0).acosh() / t;
                out.push((t, a / amp0.abs(), sm));
            }
        }
        println!("RT ({name}): sigma_theory {sigma:.3}/s; a0 {amp0:.4e}");
        for (t, r, sm) in &out {
            println!("   t {t:.2} a/a0 {r:.3} (cosh(sigma t) = {:.3}) sigma_meas = acosh(a/a0)/t = {sm:.3}", (sigma * t).cosh());
        }
        res.push(out.last().unwrap().2);
    }
    for (i, sm) in res.iter().enumerate() {
        let err = (sm - sigma) / sigma;
        println!("  growth rate error variant {i}: {:+.1} %", err * 100.0);
        assert!(err.abs() < 0.25, "variant {i}: sigma_meas {sm} vs {sigma}");
    }
}

fn sphere_cfg(dims: [u32; 3], dx: f32, vel: [f32; 3], kinematic: bool) -> FluidConfig {
    let mut cfg = FluidConfig::new(dims, dx);
    cfg.gravity = [0.0; 3];
    cfg.boundaries = Boundaries {
        open_lo: [true, false, false],
        open_hi: [true, false, false],
    };
    let sh = Shape::Sphere {
        center: [
            0.5 * dims[0] as f32 * dx,
            0.5 * dims[1] as f32 * dx,
            0.5 * dims[2] as f32 * dx,
        ],
        radius: 6.0 * dx,
    };
    cfg.colliders = vec![Collider {
        shape: sh,
        velocity: vel,
        angular_velocity: [0.0; 3],
        kinematic,
    }];
    cfg.projection = ProjectionKind::Exact;
    cfg
}

#[test]
fn flow_past_sphere() {
    let Some(gpu) = gpu() else { return };
    let dims = [48u32, 32, 32];
    let dx = 1.0 / 32.0;
    let mut s = FluidSystem::with_pipes(
        &gpu,
        &pipes().unwrap(),
        sphere_cfg(dims, dx, [0.0; 3], false),
    );
    s.set_velocity(|_| [1.0, 0.0, 0.0]);
    for _ in 0..3 {
        s.step(0.01);
    }
    let lab = s.read_labels();
    let [u, v, w] = s.read_velocity();
    let (nx, ny, nz) = (48usize, 32usize, 32usize);
    let (mut worst_in, mut n_solid) = (0.0f32, 0);
    for z in 0..nz {
        for y in 0..ny {
            for x in 0..nx {
                let i = x + nx * (y + ny * z);
                if lab[i] == SOLID {
                    n_solid += 1;
                    for f in [
                        u[x + (nx + 1) * (y + ny * z)],
                        u[x + 1 + (nx + 1) * (y + ny * z)],
                        v[x + nx * (y + (ny + 1) * z)],
                        v[x + nx * (y + 1 + (ny + 1) * z)],
                        w[i],
                        w[i + nx * ny],
                    ] {
                        worst_in = worst_in.max(f.abs());
                    }
                }
            }
        }
    }
    let st = s.proj.residual(&s.g);
    let outside = s
        .speed_field()
        .iter()
        .zip(&lab)
        .filter(|(_, l)| **l == FLUID)
        .map(|(v, _)| *v)
        .fold(0.0f32, f32::max);
    println!("sphere: {n_solid} solid cells, max |normal velocity| on solid faces {worst_in:.3e}; max|div| outside {:.3e} (max|D| {:.3e}), max outside speed {outside:.3}", st.max_div_after, st.max_d);
    assert!(n_solid > 500);
    assert_eq!(worst_in, 0.0);
    assert!(st.max_div_after < 1e-4, "{}", st.max_div_after);
    assert!(outside > 1.0, "flow must accelerate around the sphere");
}

#[test]
fn moving_sphere_wall_velocity() {
    let Some(gpu) = gpu() else { return };
    let dims = [48u32, 32, 32];
    let dx = 1.0 / 32.0;
    let mut s = FluidSystem::with_pipes(
        &gpu,
        &pipes().unwrap(),
        sphere_cfg(dims, dx, [0.5, 0.0, 0.0], true),
    );
    for _ in 0..4 {
        s.step(0.01);
    }
    let lab = s.read_labels();
    let [u, _, _] = s.read_velocity();
    let nx = 48usize;
    let mut checked = 0;
    for z in 0..32usize {
        for y in 0..32usize {
            for x in 1..nx {
                let (a, b) = (lab[x - 1 + nx * (y + 32 * z)], lab[x + nx * (y + 32 * z)]);
                if a == SOLID || b == SOLID {
                    assert_eq!(u[x + (nx + 1) * (y + 32 * z)], 0.5);
                    checked += 1;
                }
            }
        }
    }
    let st = s.proj.residual(&s.g);
    println!("moving sphere: {checked} solid x-faces carry u = 0.5; max|div| {:.3e}; sphere moved to x = {:.4}", st.max_div_after, match s.cfg.colliders[0].shape { Shape::Sphere { center, .. } => center[0], _ => 0.0 });
    assert!(checked > 100);
    assert!(st.max_div_after < 1e-4);
}

#[test]
fn determinism_bit_identical() {
    let Some(gpu) = gpu() else { return };
    let mut runs = vec![];
    for _ in 0..2 {
        let mut s = scenes::smoke_plume(&gpu, [24, 40, 24]);
        s.cfg.vorticity = 0.5;
        s.cfg.viscosity_iters = 4;
        s.cfg.species[0].viscosity = 1e-3;
        for _ in 0..25 {
            s.step(0.02);
        }
        let [u, v, w] = s.read_velocity();
        runs.push((s.read_species(), u, v, w, s.last_substeps));
    }
    assert_eq!(runs[0].4, runs[1].4);
    assert!(runs[0]
        .0
        .iter()
        .zip(&runs[1].0)
        .all(|(a, b)| a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())));
    for (a, b) in [
        (&runs[0].1, &runs[1].1),
        (&runs[0].2, &runs[1].2),
        (&runs[0].3, &runs[1].3),
    ] {
        assert!(
            a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits()),
            "velocity differs"
        );
    }
    assert!(
        runs[0]
            .1
            .iter()
            .chain(&runs[0].2)
            .chain(&runs[0].3)
            .all(|x| x.is_finite()),
        "NaN/inf in velocity"
    );
    assert!(runs[0].0.iter().all(|c| c[0].is_finite()));
    assert!(
        runs[0].1.iter().any(|x| x.abs() > 1e-3),
        "plume did not move"
    );
    println!(
        "determinism: two 25-step plume runs bit-identical (species, u, v, w), substeps {}",
        runs[0].4
    );
}

#[test]
fn every_scene_runs_finite_and_moves() {
    let Some(gpu) = gpu() else { return };
    for (info, mut s) in scenes::all(&gpu, 1) {
        for _ in 0..40 {
            s.step(info.dt);
        }
        let [u, v, w] = s.read_velocity();
        assert!(
            u.iter().chain(&v).chain(&w).all(|x| x.is_finite()),
            "{}: non-finite velocity",
            info.name
        );
        let c = s.read_species();
        assert!(
            c.iter()
                .all(|x| x[0].is_finite() && x[0] >= -1e-6 && x[0] <= 1.0 + 1e-5),
            "{}: species out of [0,1]",
            info.name
        );
        let tot = s.species_totals()[0];
        let umax = u
            .iter()
            .chain(&v)
            .chain(&w)
            .fold(0.0f32, |m, x| m.max(x.abs()));
        println!("{}: species total {tot:.1}, max|u| {umax:.2}", info.name);
        assert!(tot > 1.0 && umax > 0.05, "{}: nothing happens", info.name);
    }
}

/// More colliders than the old 16-entry table: every one of 40 small spheres solidifies its centre cell (each its
/// own record), and replacing them with none frees every cell.
#[test]
fn forty_colliders_all_act_and_removing_them_frees_their_cells() {
    let Some(gpu) = gpu() else { return };
    let dims = [64u32, 32, 64];
    let dx = 1.0 / 32.0;
    let mut cfg = FluidConfig::new(dims, dx);
    cfg.gravity = [0.0; 3];
    cfg.substeps = Some(1);
    let mut centres = Vec::new();
    for i in 0..8 {
        for k in 0..5 {
            centres.push([
                (4.0 + 7.5 * i as f32) * dx,
                16.0 * dx,
                (6.0 + 12.0 * k as f32) * dx,
            ]);
        }
    }
    cfg.colliders = centres
        .iter()
        .map(|&c| {
            Collider::fixed(Shape::Sphere {
                center: c,
                radius: 1.5 * dx,
            })
        })
        .collect();
    let mut s = FluidSystem::with_pipes(&gpu, &pipes().unwrap(), cfg);
    s.step(0.01);
    let lab = s.read_labels();
    let sid: Vec<u32> = gpu.read(&s.g.solid, s.n_cells());
    let cell = |c: [f32; 3]| {
        let q = c.map(|v| (v / dx) as usize);
        q[0] + 64 * (q[1] + 32 * q[2])
    };
    let mut ids: Vec<u32> = centres.iter().map(|&c| sid[cell(c)]).collect();
    assert!(
        centres.iter().all(|&c| lab[cell(c)] == SOLID),
        "every sphere's centre cell is solid"
    );
    ids.sort();
    ids.dedup();
    println!(
        "40 colliders: {} distinct records hold their centre cells",
        ids.len()
    );
    assert_eq!(ids.len(), 40);
    assert_eq!(ids, (1..=40).collect::<Vec<u32>>());
    s.set_colliders(&[]);
    s.step(0.01);
    assert!(
        s.read_labels().iter().all(|&l| l != SOLID),
        "no collider left, no solid cell"
    );
}

/// A capsule along x spinning about z (no translation): every face between one of its cells and the medium
/// carries the normal component of `ω × (face − centre)` (the analytic surface velocity), and the medium is
/// dragged the way it turns: up beside the +x end, down beside the −x end.
#[test]
fn a_spinning_capsule_drags_the_medium_with_its_surface_velocity() {
    let Some(gpu) = gpu() else { return };
    let (nx, ny, nz) = (64usize, 48usize, 32usize);
    let dims = [nx as u32, ny as u32, nz as u32];
    let dx = 1.0 / 32.0;
    let mut cfg = FluidConfig::new(dims, dx);
    cfg.gravity = [0.0; 3];
    cfg.substeps = Some(1);
    cfg.projection = ProjectionKind::Exact;
    let c = [1.0, 0.75, 0.5];
    let omega = 2.0f32;
    cfg.colliders = vec![Collider {
        shape: Shape::Capsule {
            a: [c[0] - 0.5, c[1], c[2]],
            b: [c[0] + 0.5, c[1], c[2]],
            radius: 0.1,
        },
        velocity: [0.0; 3],
        angular_velocity: [0.0, 0.0, omega],
        kinematic: false,
    }];
    let mut s = FluidSystem::with_pipes(&gpu, &pipes().unwrap(), cfg);
    for _ in 0..3 {
        s.step(0.01);
    }
    let lab = s.read_labels();
    let [_, v, _] = s.read_velocity();
    // y faces between a solid cell and a non-solid one: v = (ω × r).y = ω (x − cx)
    let (mut checked, mut worst) = (0, 0.0f32);
    for z in 0..nz {
        for y in 1..ny {
            for x in 0..nx {
                let (lo, hi) = (lab[x + nx * (y - 1 + ny * z)], lab[x + nx * (y + ny * z)]);
                if (lo == SOLID) != (hi == SOLID) {
                    let fx = (x as f32 + 0.5) * dx;
                    let want = omega * (fx - c[0]);
                    worst = worst.max((v[x + nx * (y + (ny + 1) * z)] - want).abs());
                    checked += 1;
                }
            }
        }
    }
    // the medium beside each end, just above and below the capsule's axis, at its middle depth
    let zc = (c[2] / dx) as usize;
    let mean_v = |x0: f32, x1: f32| {
        let (mut sum, mut n) = (0.0f64, 0);
        for y in 0..ny {
            for x in 0..nx {
                let (px, py) = ((x as f32 + 0.5) * dx, (y as f32 + 0.5) * dx);
                if px > x0
                    && px < x1
                    && (py - c[1]).abs() < 0.2
                    && lab[x + nx * (y + ny * zc)] == FLUID
                {
                    sum += 0.5
                        * (v[x + nx * (y + (ny + 1) * zc)] + v[x + nx * (y + 1 + (ny + 1) * zc)])
                            as f64;
                    n += 1;
                }
            }
        }
        sum / n.max(1) as f64
    };
    let (right, left) = (
        mean_v(c[0] + 0.3, c[0] + 0.6),
        mean_v(c[0] - 0.6, c[0] - 0.3),
    );
    println!("spinning capsule: {checked} wall y-faces, worst |v - ω (x - cx)| {worst:.2e} m/s; medium beside the +x end {right:+.3} m/s, beside the −x end {left:+.3} m/s (surface speed there ±{:.2})", omega * 0.45);
    assert!(checked > 100);
    assert!(
        worst < 1e-4,
        "wall faces carry the analytic surface velocity ({worst})"
    );
    assert!(
        right > 0.05 && left < -0.05,
        "the medium turns with the capsule ({right}, {left})"
    );
    assert!(
        (right + left).abs() < 0.1 * (right - left),
        "symmetric about the centre ({right}, {left})"
    );
}

/// A kinematic collider moves on the GPU; setting the same pose again puts it back (the table must not take the
/// records it last uploaded for what the GPU holds).
#[test]
fn setting_a_moved_collider_back_to_its_start_moves_it_back() {
    let Some(gpu) = gpu() else { return };
    let dims = [32u32, 16, 16];
    let dx = 1.0 / 16.0;
    let start = Collider::moving(
        Shape::Sphere {
            center: [0.5, 0.5, 0.5],
            radius: 0.2,
        },
        [2.0, 0.0, 0.0],
    );
    let mut cfg = FluidConfig::new(dims, dx);
    cfg.substeps = Some(1);
    cfg.colliders = vec![start];
    let mut s = FluidSystem::with_pipes(&gpu, &pipes().unwrap(), cfg);
    // several steps in one submission: the last one sees the collider moved by the ones before
    let solid_x = |s: &FluidSystem| {
        let lab = s.read_labels();
        let xs: Vec<f32> = lab
            .iter()
            .enumerate()
            .filter(|(_, &l)| l == SOLID)
            .map(|(i, _)| ((i % 32) as f32 + 0.5) * dx)
            .collect();
        xs.iter().sum::<f32>() / xs.len().max(1) as f32
    };
    let run = |s: &mut FluidSystem| {
        s.begin_submit();
        let mut enc = gpu.device.create_command_encoder(&Default::default());
        for _ in 0..4 {
            s.encode_step(&mut enc, 0.05).unwrap();
        }
        gpu.queue.submit([enc.finish()]);
    };
    run(&mut s);
    let moved = solid_x(&s);
    s.set_colliders(&[start]);
    s.step(0.05);
    let back = solid_x(&s);
    println!("moving collider: centre x {moved:.3} at the fourth step of a submission (0.9 expected: it moves before each step), {back:.3} one step after setting the start pose (0.6)");
    assert!((moved - 0.9).abs() < dx, "{moved}");
    assert!((back - 0.6).abs() < dx, "{back}");
}
