use nf_core::Gpu;
use nf_liquid::*;
use std::sync::{Arc, Mutex, OnceLock};

static G: OnceLock<Option<Arc<Gpu>>> = OnceLock::new();
/// the GPU is shared by every test: one at a time keeps the timings and the memory sane
static LOCK: Mutex<()> = Mutex::new(());
fn gpu() -> Option<Arc<Gpu>> {
    G.get_or_init(Gpu::new).clone()
}

fn stats(ps: &[[f32; 4]], vs: &[[f32; 4]]) -> (usize, f32, [f32; 3]) {
    let mut n = 0;
    let mut vmax = 0.0f32;
    let mut c = [0.0f64; 3];
    for (p, v) in ps.iter().zip(vs) {
        if p[3] < 0.0 {
            continue;
        }
        n += 1;
        vmax = vmax.max((v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt());
        for a in 0..3 {
            c[a] += p[a] as f64;
        }
    }
    (
        n,
        vmax,
        [
            (c[0] / n as f64) as f32,
            (c[1] / n as f64) as f32,
            (c[2] / n as f64) as f32,
        ],
    )
}

fn pool(gpu: &Arc<Gpu>, dims: [u32; 3], dx: f32, h: f32) -> LiquidSystem {
    let mut c = LiquidConfig::new(dims, dx);
    c.capacity = dims[0] * dims[1] * dims[2] * 8;
    let mut s = LiquidSystem::new(gpu, c);
    let d = s.cfg.domain();
    s.seed_box([0.0; 3], [d[0], h, d[2]], 0, [0.0; 3]);
    s
}

// ------------------------------------------------------------------------------------------------ (a) projection with interior AIR

use nf_solver::{face_counts, MacBuffers, Projection, FLUID, SOLID};

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> f32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((self.0 >> 40) as f32) / (1u64 << 24) as f32
    }
}

/// Liquid with a free surface: `lab(x,y,z)` gives AIR(0) / FLUID(1) / SOLID(2), density 1 (or `dens`), closed borders,
/// the beta rules of the liquid kernels (air-air faces 0, liquid-air faces the liquid side's, wall faces 0).
fn liquid_case(
    gpu: &Arc<Gpu>,
    dims: [u32; 3],
    lab: impl Fn(usize, usize, usize) -> u32,
    dens: impl Fn(usize, usize, usize) -> f32,
    amp: f32,
    seed: u64,
) -> MacBuffers {
    let [nx, ny, nz] = dims.map(|d| d as usize);
    let mut g = MacBuffers::new(gpu, dims);
    let ci = |x: usize, y: usize, z: usize| x + nx * (y + ny * z);
    let mut l = vec![0u32; nx * ny * nz];
    let mut r = vec![1.0f32; nx * ny * nz];
    for z in 0..nz {
        for y in 0..ny {
            for x in 0..nx {
                l[ci(x, y, z)] = lab(x, y, z);
                r[ci(x, y, z)] = dens(x, y, z);
            }
        }
    }
    let fc = face_counts(dims);
    let mut rng = Rng(seed);
    let mut bs = [
        vec![0.0f32; fc[0]],
        vec![0.0f32; fc[1]],
        vec![0.0f32; fc[2]],
    ];
    let mut vs = [
        vec![0.0f32; fc[0]],
        vec![0.0f32; fc[1]],
        vec![0.0f32; fc[2]],
    ];
    let d = [nx, ny, nz];
    for a in 0..3 {
        let mut m = d;
        m[a] += 1;
        for z in 0..m[2] {
            for y in 0..m[1] {
                for x in 0..m[0] {
                    let c = [x, y, z];
                    let fi = x + m[0] * (y + m[1] * z);
                    let mut beta = 0.0;
                    if c[a] > 0 && c[a] < d[a] {
                        let mut lo = c;
                        lo[a] -= 1;
                        let (il, ih) = (ci(lo[0], lo[1], lo[2]), ci(c[0], c[1], c[2]));
                        let (ll, lh) = (l[il], l[ih]);
                        if ll != SOLID && lh != SOLID {
                            beta = match (ll == FLUID, lh == FLUID) {
                                (true, true) => 1.0 / (0.5 * (r[il] + r[ih])),
                                (true, false) => 1.0 / r[il],
                                (false, true) => 1.0 / r[ih],
                                _ => 0.0,
                            };
                        }
                    }
                    bs[a][fi] = beta;
                    vs[a][fi] = if beta > 0.0 {
                        amp * (rng.next() - 0.5)
                    } else {
                        0.0
                    };
                }
            }
        }
    }
    gpu.upload(&g.label, &l);
    gpu.upload(&g.bx, &bs[0]);
    gpu.upload(&g.by, &bs[1]);
    gpu.upload(&g.bz, &bs[2]);
    gpu.upload(&g.u, &vs[0]);
    gpu.upload(&g.v, &vs[1]);
    gpu.upload(&g.w, &vs[2]);
    g.singular = false;
    g
}

fn blob_labels(x: usize, y: usize, z: usize) -> u32 {
    let (fx, fy, fz) = (x as f32 - 16.0, y as f32 - 22.0, z as f32 - 16.0);
    if y < 9 {
        FLUID
    } else if (fx * fx + fy * fy + fz * fz).sqrt() < 5.0 {
        FLUID
    } else if (x as f32 - 8.0).powi(2) + (y as f32 - 12.0).powi(2) + (z as f32 - 22.0).powi(2) < 9.0
    {
        SOLID
    } else if y >= 9 && y < 14 && x > 20 && z < 10 {
        FLUID // a free-surface step next to the pool
    } else {
        0
    }
}

#[test]
fn projection_with_interior_air() {
    let _l = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let Some(gpu) = gpu() else { return };
    let dims = [32u32, 32, 32];
    let layered = |_: usize, y: usize, _: usize| if y < 6 { 3.0 } else { 1.0 };
    for (name, dens) in [
        (
            "uniform density",
            Box::new(|_: usize, _: usize, _: usize| 1.0f32)
                as Box<dyn Fn(usize, usize, usize) -> f32>,
        ),
        ("1:3 layers", Box::new(layered)),
    ] {
        for (kind, tol) in [
            (ProjectionKind::Exact, 2e-4f32),
            (
                ProjectionKind::Multigrid {
                    vcycles: 2,
                    pre: 2,
                    post: 2,
                },
                2e-2,
            ),
            (
                ProjectionKind::Multigrid {
                    vcycles: 4,
                    pre: 2,
                    post: 2,
                },
                3e-3,
            ),
            (ProjectionKind::Rbgs { iters: 200 }, 2e-3),
        ] {
            let g = liquid_case(&gpu, dims, blob_labels, &dens, 2.0, 5);
            let mut p = Projection::new(&gpu, dims, kind);
            let mut enc = gpu.device.create_command_encoder(&Default::default());
            p.encode(&mut enc, &g).unwrap();
            gpu.queue.submit([enc.finish()]);
            let st = p.residual(&g);
            let lab: Vec<u32> = gpu.read(&g.label, g.n_cells());
            let q: Vec<f32> = gpu.read(&g.q, g.n_cells());
            let qmax_air = lab
                .iter()
                .zip(&q)
                .filter(|(l, _)| **l != FLUID)
                .map(|(_, q)| q.abs())
                .fold(0.0f32, f32::max);
            let rel = st.max_div_after / st.max_d;
            println!("{name:16} {kind:?}: max|D| {:.3e} max|div after| (fluid cells) {:.3e} ratio {rel:.3e} [tol {tol}]  max|q| in air/solid {qmax_air:e}", st.max_d, st.max_div_after);
            assert_eq!(qmax_air, 0.0, "q must be 0 outside fluid cells");
            assert!(rel < tol, "{name} {kind:?}: {rel}");
        }
    }
}

#[test]
fn multigrid_convergence_with_free_surface() {
    let _l = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let Some(gpu) = gpu() else { return };
    let dims = [32u32, 32, 32];
    for damp in [1.0f32, 0.9, 0.7, 0.5] {
        let g = liquid_case(&gpu, dims, blob_labels, |_, _, _| 1.0, 2.0, 5);
        let mut p = Projection::new(&gpu, dims, ProjectionKind::Exact);
        p.coarse_damp = damp;
        let mut enc = gpu.device.create_command_encoder(&Default::default());
        p.encode_divergence(&mut enc, &g);
        gpu.queue.submit([enc.finish()]);
        let n = g.n_cells();
        let mut norms = vec![p.residual(&g).l2_d];
        for k in 1..=8u32 {
            gpu.upload(&g.q, &vec![0.0f32; n]);
            p.set_kind(ProjectionKind::Multigrid {
                vcycles: k,
                pre: 2,
                post: 2,
            });
            let mut enc = gpu.device.create_command_encoder(&Default::default());
            p.encode_solve(&mut enc, &g);
            gpu.queue.submit([enc.finish()]);
            norms.push(p.residual(&g).l2_residual);
        }
        let r: Vec<String> = norms
            .iter()
            .map(|v| format!("{:.2e}", v / norms[0]))
            .collect();
        println!(
            "coarse_damp {damp}: residual/|D| after 0..8 V(2,2) cycles: {}",
            r.join(" ")
        );
        if damp >= 0.9 {
            assert!(
                norms.windows(2).all(|w| w[1] < w[0]),
                "the V-cycle must contract with interior AIR cells (coarse_damp {damp})"
            );
            assert!(norms[8] < 1e-4 * norms[0]);
        }
    }
}

// ------------------------------------------------------------------------------------------------ helpers

fn percentile_x(ps: &[[f32; 4]], q: f32) -> f32 {
    let mut xs: Vec<f32> = ps.iter().filter(|p| p[3] >= 0.0).map(|p| p[0]).collect();
    xs.sort_by(|a, b| a.partial_cmp(b).unwrap());
    xs[((xs.len() - 1) as f32 * q) as usize]
}

fn dam_break(
    gpu: &Arc<Gpu>,
    species: LiquidSpecies,
    dims: [u32; 3],
    dx: f32,
    dam_w: f32,
    h0: f32,
) -> LiquidSystem {
    let mut c = LiquidConfig::new(dims, dx);
    c.species = vec![species];
    c.capacity = dims[0] * dims[1] * dims[2] * 8;
    let mut s = LiquidSystem::new(gpu, c);
    let d = s.cfg.domain();
    s.seed_box([0.0; 3], [dam_w, h0, d[2]], 0, [0.0; 3]);
    s
}

/// Front position history of a dam break: `(t, x_front)` every `every` steps; the front is the 99.9th percentile of x.
fn run_dam(s: &mut LiquidSystem, dt: f32, steps: u32, every: u32) -> Vec<(f32, f32)> {
    let mut out = vec![(0.0, percentile_x(&s.read_particles(), 0.999))];
    for i in 1..=steps {
        s.step(dt);
        if i % every == 0 {
            out.push((s.time, percentile_x(&s.read_particles(), 0.999)));
        }
    }
    out
}

fn slope(h: &[(f32, f32)], t0: f32, t1: f32) -> f32 {
    let v: Vec<&(f32, f32)> = h.iter().filter(|(t, _)| *t >= t0 && *t <= t1).collect();
    let n = v.len() as f32;
    let (mt, mx) = (
        v.iter().map(|p| p.0).sum::<f32>() / n,
        v.iter().map(|p| p.1).sum::<f32>() / n,
    );
    let num: f32 = v.iter().map(|p| (p.0 - mt) * (p.1 - mx)).sum();
    let den: f32 = v.iter().map(|p| (p.0 - mt).powi(2)).sum();
    num / den
}

// ------------------------------------------------------------------------------------------------ (b) volume

#[test]
fn volume_is_conserved_in_a_sloshing_tank() {
    let _l = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let Some(gpu) = gpu() else { return };
    let (dims, dx) = ([64u32, 32, 16], 0.025f32);
    let mut c = LiquidConfig::new(dims, dx);
    c.capacity = dims[0] * dims[1] * dims[2] * 8;
    let mut s = LiquidSystem::new(&gpu, c);
    let d = s.cfg.domain();
    // a tilted free surface: the tank is released from a slope and sloshes
    s.seed_sdf([0.0; 3], d, 0, [0.0; 3], |p| {
        p[1] - (0.35 + 0.2 * (p[0] / d[0] - 0.5))
    });
    let n0 = s.alive_count();
    let v0 = s.volume_estimate();
    let mut worst = 0.0f64;
    let mut ymax = 0.0f32;
    for i in 1..=500 {
        s.step(0.01);
        if i % 25 == 0 {
            let ps = s.read_particles();
            let n = ps.iter().filter(|p| p[3] >= 0.0).count();
            assert_eq!(n, n0, "particle count changed at step {i}");
            let v = volume_of(&ps, dims, dx, 8);
            worst = worst.max(((v - v0) / v0).abs());
            ymax = ymax.max(ps.iter().map(|p| p[1]).fold(0.0, f32::max));
        }
    }
    println!("sloshing tank: {n0} particles, alive count constant over 500 steps, volume estimate {v0:.5} m^3, worst drift {:.3} %, highest particle {ymax:.3} m", worst * 100.0);
    assert!(worst < 0.02, "volume drift {worst}");
}

// ------------------------------------------------------------------------------------------------ (c) hydrostatic

#[test]
fn hydrostatic_pool_at_rest() {
    let _l = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let Some(gpu) = gpu() else { return };
    let (dims, dx, h) = ([32u32, 32, 16], 0.025f32, 0.4f32);
    let mut s = pool(&gpu, dims, dx, h);
    let gh = (9.81 * h).sqrt();
    for _ in 0..150 {
        s.step(0.01);
    }
    let mut vmax = 0.0f32;
    for _ in 0..10 {
        for _ in 0..10 {
            s.step(0.01);
        }
        let (ps, vs) = (s.read_particles(), s.read_velocities());
        vmax = vmax.max(stats(&ps, &vs).1);
    }
    let ps = s.read_particles();
    let (nx, nz) = (dims[0] as usize, dims[2] as usize);
    let mut top = vec![0.0f32; nx * nz];
    for p in &ps {
        let (cx, cz) = (
            ((p[0] / dx) as usize).min(nx - 1),
            ((p[2] / dx) as usize).min(nz - 1),
        );
        top[cx + nx * cz] = top[cx + nx * cz].max(p[1]);
    }
    let mean_top = top.iter().sum::<f32>() / top.len() as f32;
    let (lo, hi) = (
        top.iter().cloned().fold(f32::MAX, f32::min),
        top.iter().cloned().fold(0.0, f32::max),
    );
    println!("hydrostatic: max particle speed over t=1.5..2.5 s {vmax:.4} m/s = {:.4} sqrt(gH) (limit 0.05); surface height (mean top particle) {mean_top:.4} vs {h} (error {:.2} cells, limit 1), column range {lo:.3}..{hi:.3}", vmax / gh, (mean_top - h) / dx);
    assert!(vmax < 0.05 * gh);
    assert!((mean_top - h).abs() < dx);
}

// ------------------------------------------------------------------------------------------------ (d) dam break

#[test]
fn dam_break_front_matches_ritter() {
    let _l = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let Some(gpu) = gpu() else { return };
    let (h0, w0, dx) = (0.6f32, 0.6f32, 0.025f32);
    let mut s = dam_break(&gpu, LiquidSpecies::water(), [160, 48, 16], dx, w0, h0);
    let hist = run_dam(&mut s, 0.005, 160, 4);
    let ritter = 2.0 * (9.81 * h0).sqrt();
    let wall = 160.0 * dx;
    // before the front reaches the far wall (and after the initial collapse transient)
    let sl = slope(&hist, 0.2, 0.55);
    let at = |t: f32| {
        hist.iter()
            .min_by(|a, b| (a.0 - t).abs().partial_cmp(&(b.0 - t).abs()).unwrap())
            .unwrap()
    };
    println!("dam break (h0 {h0} m, dam width {w0} m, {} particles, dx {dx}): Ritter speed 2 sqrt(g h0) = {ritter:.3} m/s", s.particle_slots());
    for t in [0.1f32, 0.2, 0.3, 0.4, 0.5, 0.6] {
        let (tt, x) = *at(t);
        println!("  t {tt:.3}: front x {x:.3} m, Ritter x0 + 2 sqrt(g h0) t = {:.3} m, ratio of travelled distance {:.3}", w0 + ritter * tt, (x - w0) / (ritter * tt));
    }
    println!("  front speed (fit t 0.2..0.55) {sl:.3} m/s, ratio to Ritter {:.3} (tolerance 0.75..1.25); far wall at {wall} m", sl / ritter);
    assert!((sl / ritter - 1.0).abs() < 0.25, "ratio {}", sl / ritter);
}

// ------------------------------------------------------------------------------------------------ (e) colliders

#[test]
fn no_particle_ends_inside_a_collider() {
    let _l = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let Some(gpu) = gpu() else { return };
    let (dims, dx) = ([96u32, 40, 24], 0.025f32);
    let mut c = LiquidConfig::new(dims, dx);
    c.capacity = dims[0] * dims[1] * dims[2] * 8;
    c.colliders = vec![
        Collider::fixed(Shape::Box {
            center: [1.2, 0.15, 0.3],
            half: [0.15, 0.15, 0.15],
        }),
        Collider::fixed(Shape::Sphere {
            center: [1.7, 0.25, 0.3],
            radius: 0.2,
        }),
        Collider::fixed(Shape::Capsule {
            a: [0.9, 0.0, 0.15],
            b: [0.9, 0.5, 0.15],
            radius: 0.06,
        }),
        Collider::moving(
            Shape::Sphere {
                center: [0.3, 0.8, 0.3],
                radius: 0.12,
            },
            [0.6, -0.3, 0.0],
        ),
    ];
    let mut s = LiquidSystem::new(&gpu, c);
    s.seed_box([0.0; 3], [0.5, 0.7, 0.6], 0, [0.0; 3]);
    let mut worst = f32::MAX;
    for i in 0..200 {
        s.step(0.01);
        if i % 10 == 9 {
            for p in s.read_particles() {
                for c in &s.cfg.colliders {
                    worst = worst.min(shape_sdf(&c.shape, [p[0], p[1], p[2]]));
                }
            }
        }
    }
    println!("{} particles, 4 colliders (box, sphere, capsule, moving sphere), 200 steps: minimum collider distance of any particle {:.5} m = {:.3} cells (inside would be < 0)", s.alive_count(), worst, worst / dx);
    assert!(worst >= 0.0, "a particle is inside a collider: {worst}");
}

// ------------------------------------------------------------------------------------------------ (f) two liquids

#[test]
fn two_liquids_form_stable_layers() {
    let _l = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let Some(gpu) = gpu() else { return };
    let (dims, dx) = ([48u32, 32, 16], 0.025f32);
    let mut c = LiquidConfig::new(dims, dx);
    let mut heavy = LiquidSpecies::water();
    heavy.name = "heavy".into();
    heavy.density = 3000.0;
    c.species = vec![LiquidSpecies::water(), heavy];
    c.ref_density = Some(1000.0);
    c.capacity = dims[0] * dims[1] * dims[2] * 8;
    let mut s = LiquidSystem::new(&gpu, c);
    let d = s.cfg.domain();
    s.seed_box([0.0; 3], [0.5 * d[0], 0.5, d[2]], 1, [0.0; 3]); // heavy, left
    s.seed_box([0.5 * d[0], 0.0, 0.0], [d[0], 0.5, d[2]], 0, [0.0; 3]); // light, right
    let layer_stats = |ps: &[[f32; 4]]| {
        let mut hv: Vec<f32> = ps.iter().filter(|p| p[3] > 0.5).map(|p| p[1]).collect();
        let mut lt: Vec<f32> = ps
            .iter()
            .filter(|p| p[3] >= 0.0 && p[3] < 0.5)
            .map(|p| p[1])
            .collect();
        hv.sort_by(|a, b| a.partial_cmp(b).unwrap());
        lt.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let q = |v: &Vec<f32>, f: f32| v[((v.len() - 1) as f32 * f) as usize];
        let heavy_above = hv.iter().filter(|&&y| y > q(&lt, 0.5)).count() as f32 / hv.len() as f32;
        (
            q(&hv, 0.5),
            q(&lt, 0.5),
            q(&hv, 0.95),
            q(&lt, 0.05),
            heavy_above,
        )
    };
    let mut snaps = vec![];
    for i in 1..=800 {
        s.step(0.01);
        if i == 500 || i == 650 || i == 800 {
            snaps.push(layer_stats(&s.read_particles()));
        }
    }
    let vs = s.read_velocities();
    let ps = s.read_particles();
    let vmax = stats(&ps, &vs).1;
    for (k, st) in snaps.iter().enumerate() {
        println!("t={:.2}s: median y heavy {:.3} (ideal 0.125) light {:.3} (ideal 0.375); heavy 95th percentile {:.3}, light 5th percentile {:.3} (ideal 0.25 both, internal waves still moving the interface); heavy particles above the light median: {:.2} %", 5.0 + 1.5 * k as f32, st.0, st.1, st.2, st.3, st.4 * 100.0);
    }
    println!("max particle speed at the end {vmax:.3} m/s");
    let last = snaps.last().unwrap();
    assert!((last.0 - 0.125).abs() < dx, "heavy median");
    assert!((last.1 - 0.375).abs() < 0.8 * dx, "light median");
    assert!(last.4 < 0.02, "heavy above the light median");
    assert!(
        (snaps[2].0 - snaps[0].0).abs() < 0.25 * dx && (snaps[2].1 - snaps[0].1).abs() < 0.25 * dx,
        "layers must be stable between t=5 s and 8 s"
    );
}

// ------------------------------------------------------------------------------------------------ (g) viscosity

#[test]
fn honey_spreads_slower_than_water() {
    let _l = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let Some(gpu) = gpu() else { return };
    let (h0, w0, dx) = (0.5f32, 0.4f32, 0.025f32);
    let mut res = vec![];
    for sp in [LiquidSpecies::water(), LiquidSpecies::honey()] {
        let name = sp.name.clone();
        let mut s = dam_break(&gpu, sp, [128, 40, 16], dx, w0, h0);
        let hist = run_dam(&mut s, 0.005, 200, 4);
        let sl = slope(&hist, 0.2, 0.7);
        let x1 = hist.iter().find(|h| h.0 >= 0.99).unwrap().1;
        println!("{name}: front speed (fit t 0.2..0.7) {sl:.3} m/s, front at t=1 s {x1:.3} m");
        res.push((sl, x1));
    }
    println!(
        "honey / water front speed ratio {:.3}, front distance ratio at t=1 s {:.3}",
        res[1].0 / res[0].0,
        (res[1].1 - w0) / (res[0].1 - w0)
    );
    assert!(res[1].0 < 0.7 * res[0].0 && res[1].1 < res[0].1);
}

// ------------------------------------------------------------------------------------------------ (h) determinism

#[test]
fn counts_and_centre_of_mass_are_reproducible() {
    let _l = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let Some(gpu) = gpu() else { return };
    let mut runs = vec![];
    for _ in 0..2 {
        let mut s = dam_break(&gpu, LiquidSpecies::water(), [64, 32, 16], 0.025, 0.4, 0.5);
        for _ in 0..150 {
            s.step(0.01);
        }
        let (ps, vs) = (s.read_particles(), s.read_velocities());
        let (n, _, c) = stats(&ps, &vs);
        runs.push((n, c, ps));
    }
    let dc = (0..3)
        .map(|a| (runs[0].1[a] - runs[1].1[a]).abs())
        .fold(0.0, f32::max);
    let identical = runs[0].2 == runs[1].2;
    println!("two runs: counts {} / {}, centre of mass {:?} / {:?} (max diff {dc:e} m), positions bit-identical: {identical}", runs[0].0, runs[1].0, runs[0].1, runs[1].1);
    assert_eq!(runs[0].0, runs[1].0);
    assert!(dc < 1e-3);
}

/// Particles appended where a collider stands are dropped on the GPU before the first step (whatever wrote the
/// colliders: here the CPU, with no CPU filtering of the points), and the rest keep their count through steps.
#[test]
fn appended_particles_inside_a_collider_are_dropped_and_the_rest_kept() {
    let _l = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let Some(gpu) = gpu() else { return };
    let (dims, dx) = ([32u32, 32, 32], 1.0 / 32.0);
    let mut c = LiquidConfig::new(dims, dx);
    c.capacity = 32 * 32 * 32 * 8;
    c.substeps = Substeps::Fixed(1);
    let ball = Shape::Sphere {
        center: [0.5, 0.3, 0.5],
        radius: 0.15,
    };
    c.colliders = vec![Collider::fixed(ball)];
    let mut s = LiquidSystem::new(&gpu, c.clone());
    // a lattice over the low half, ignoring the collider (as a host's fill does)
    let mut ps = Vec::new();
    for z in 0..64 {
        for y in 0..32 {
            for x in 0..64 {
                ps.push([
                    (x as f32 + 0.5) * 0.5 * dx,
                    (y as f32 + 0.5) * 0.5 * dx,
                    (z as f32 + 0.5) * 0.5 * dx,
                    0.0,
                ]);
            }
        }
    }
    let margin = c.collider_margin * dx;
    let outside = ps
        .iter()
        .filter(|p| shape_sdf(&ball, [p[0], p[1], p[2]]) >= margin)
        .count();
    s.append_points(&ps, [0.0; 3]);
    s.step(0.0);
    let after = s.alive_count();
    for _ in 0..50 {
        s.step(0.01);
    }
    let later = s.alive_count();
    println!("appended {} particles, {} start outside the collider's margin: {} alive after the first step, {} after 50 more", ps.len(), outside, after, later);
    assert_eq!(after, outside);
    assert_eq!(later, outside, "closed box: no particle lost");
}
