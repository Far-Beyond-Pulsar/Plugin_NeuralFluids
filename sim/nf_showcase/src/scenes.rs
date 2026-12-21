//! The seven gas / smoke / mixing showcase scenes. Units are metres and seconds, Y is up.
use crate::fields::{Axis, DensityMode};
use crate::{Look, Show, SliceSpec};
use nf_core::Gpu;
use nf_render::{GroundStyle, Scene, VolumeSettings};
use nf_solver::domain::*;
use nf_solver::fluid::*;
use nf_solver::projection::ProjectionKind;
use nf_solver::quality::Turbulence;
use std::f32::consts::{PI, TAU};
use std::sync::Arc;

pub const NAMES: [&str; 7] = ["plume_sphere", "hot_plume_box", "rayleigh_taylor", "gas_pour", "pillar_wind", "vortex_rings", "sphere_wake"];

fn faithful() -> ProjectionKind {
    ProjectionKind::Multigrid { vcycles: 2, pre: 2, post: 2 }
}
const SOLVER: &str = "Faithful: multigrid 2\u{00d7}V(2,2), MacCormack smoke";

fn hash(i: i32, j: i32, k: i32, seed: u32) -> f32 {
    let mut h = (i as u32).wrapping_mul(0x8DA6_B343) ^ (j as u32).wrapping_mul(0xD816_3841) ^ (k as u32).wrapping_mul(0xCB1A_B31F) ^ seed.wrapping_mul(0x9E37_79B9);
    h ^= h >> 15;
    h = h.wrapping_mul(0x2C1B_3C6D);
    h ^= h >> 12;
    h = h.wrapping_mul(0x297A_2D39);
    h ^= h >> 15;
    (h & 0xFFFFFF) as f32 / 16777216.0
}
/// smooth value noise in 0..1
fn vnoise(p: [f32; 3], seed: u32) -> f32 {
    let (i, j, k) = (p[0].floor() as i32, p[1].floor() as i32, p[2].floor() as i32);
    let f = |v: f32| {
        let t = v - v.floor();
        t * t * (3.0 - 2.0 * t)
    };
    let (tx, ty, tz) = (f(p[0]), f(p[1]), f(p[2]));
    let mut acc = 0.0;
    for dz in 0..2 {
        for dy in 0..2 {
            for dx in 0..2 {
                let w = (if dx == 1 { tx } else { 1.0 - tx }) * (if dy == 1 { ty } else { 1.0 - ty }) * (if dz == 1 { tz } else { 1.0 - tz });
                acc += w * hash(i + dx, j + dy, k + dz, seed);
            }
        }
    }
    acc
}
fn fbm(p: [f32; 3], oct: u32, seed: u32) -> f32 {
    let (mut a, mut s, mut n, mut norm) = (1.0, 1.0, 0.0, 0.0);
    for o in 0..oct {
        n += a * vnoise([p[0] * s, p[1] * s, p[2] * s], seed + o);
        norm += a;
        a *= 0.5;
        s *= 2.0;
    }
    n / norm
}
fn smoothstep(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}
fn lerp3(a: [f32; 3], b: [f32; 3], t: f32) -> [f32; 3] {
    [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t]
}
fn cells(dims: [u32; 3]) -> impl Iterator<Item = (usize, [usize; 3])> {
    let n = (dims[0] * dims[1] * dims[2]) as usize;
    (0..n).map(move |i| (i, [i % dims[0] as usize, (i / dims[0] as usize) % dims[1] as usize, i / (dims[0] * dims[1]) as usize]))
}

fn sun(dir: [f32; 3]) -> Box<dyn Fn(&mut Scene)> {
    sun_floor(dir, 1.0)
}

/// Sun direction plus a floor brightness factor (darker floors make white smoke stand out).
fn sun_floor(dir: [f32; 3], k: f32) -> Box<dyn Fn(&mut Scene)> {
    Box::new(move |s: &mut Scene| {
        let l = (dir[0] * dir[0] + dir[1] * dir[1] + dir[2] * dir[2]).sqrt();
        s.sun.dir = [dir[0] / l, dir[1] / l, dir[2] / l];
        s.sky.zenith = [0.05, 0.08, 0.16];
        s.sky.horizon = [0.2, 0.24, 0.32];
        s.sky.ground = [0.05, 0.05, 0.06];
        let g = s.ground.as_mut().unwrap();
        g.haze = 0.003;
        g.style = GroundStyle::Checker { size: 0.5, a: [0.30 * k, 0.31 * k, 0.33 * k], b: [0.23 * k, 0.24 * k, 0.26 * k] };
    })
}

pub fn build(gpu: &Arc<Gpu>, name: &str, res: u32) -> Option<Show> {
    Some(match name {
        "plume_sphere" => plume_sphere(gpu, res),
        "hot_plume_box" => hot_plume_box(gpu, res),
        "rayleigh_taylor" => rayleigh_taylor(gpu, res),
        "gas_pour" => gas_pour(gpu, res),
        "pillar_wind" => pillar_wind(gpu, res),
        "vortex_rings" => vortex_rings(gpu, res),
        "sphere_wake" => sphere_wake(gpu, res),
        _ => return None,
    })
}

fn cfg(dims: [u32; 3], width: f32) -> FluidConfig {
    let mut c = FluidConfig::new(dims, width / dims[0] as f32);
    c.projection = faithful();
    c
}

// (a) ---------------------------------------------------------------------------------------------------------
fn plume_sphere(gpu: &Arc<Gpu>, res: u32) -> Show {
    let dims = [res * 3 / 4, res * 5 / 4, res * 3 / 4];
    let w = 2.0;
    let mut c = cfg(dims, w);
    let cx = w * 0.5;
    c.ambient_density = 1.2;
    let mut smoke = Species::new("smoke", 0.5);
    smoke.extinction = 7.0;
    smoke.colour = [0.92, 0.92, 0.95];
    smoke.dissipation = 0.25;
    c.species = vec![smoke];
    c.boundaries = Boundaries { open_lo: [true, false, true], open_hi: [true, true, true] };
    c.emitters = vec![Emitter { shape: Shape::Sphere { center: [cx, 0.12, cx], radius: 0.19 }, species: Some(0), fraction: 1.0, rate: 20.0, velocity: Some([0.0, 1.0, 0.0]) }];
    c.colliders = vec![Collider::fixed(Shape::Sphere { center: [cx + 0.05, 1.2, cx], radius: 0.3 })];
    c.vorticity = 0.6;
    c.quality.turbulence = Some(Turbulence { strength: 5.0, wavelength: 0.3, octaves: 3, drift: 0.4, species_mask: true, mask_fraction: 0.2, seed: 7 });
    Show {
        name: "plume_sphere",
        title: "Smoke plume meets a sphere",
        subtitle: "buoyant smoke from a floor emitter, flowing around a fixed sphere, mild turbulence forcing",
        fluid: FluidSystem::new(gpu, c),
        dt: 0.02,
        warm_steps: 40,
        frames: 100,
        steps_per_frame: 2,
        fps: 25,
        look: Look::Mono { albedo: [0.93, 0.93, 0.95] },
        ext_scale: 1.7,
        collider_style: vec![([0.82, 0.30, 0.22], 0.25)],
        cam: Box::new(|p| ([2.7 + 0.0 * p, 1.8, -2.3], [1.0, 1.35, 1.0], 0.9)),
        tweak: sun([-0.55, 0.7, -0.45]),
        exposure: 1.0,
        vol: VolumeSettings::default(),
        hook: None,
        slice: SliceSpec { axis: Axis::Z, frac: 0.5, density: DensityMode::Fraction, density_range: Some((0.0, 1.0)), density_label: "Smoke density  [fraction]", speed_floor: 1.0 },
        solver_label: SOLVER.into(),
    }
}

// (b) ---------------------------------------------------------------------------------------------------------
fn hot_plume_box(gpu: &Arc<Gpu>, res: u32) -> Show {
    let dims = [res * 3 / 4, res * 5 / 4, res * 3 / 4];
    let w = 2.0;
    let mut c = cfg(dims, w);
    c.ambient_density = 1.2;
    let mut hot = Species::new("hot gas", 0.62);
    hot.extinction = 8.0;
    hot.colour = [0.9, 0.62, 0.38];
    hot.dissipation = 0.3;
    c.species = vec![hot];
    c.boundaries = Boundaries { open_lo: [true, false, true], open_hi: [true, true, true] };
    c.emitters = vec![Emitter { shape: Shape::Sphere { center: [0.8, 0.16, 1.0], radius: 0.25 }, species: Some(0), fraction: 1.0, rate: 6.0, velocity: None }];
    c.colliders = vec![Collider::fixed(Shape::Box { center: [1.4, 0.4, 1.0], half: [0.25, 0.4, 0.25] })];
    c.vorticity = 1.5;
    c.quality.turbulence = Some(Turbulence { strength: 16.0, wavelength: 0.3, octaves: 3, drift: 0.5, species_mask: true, mask_fraction: 0.15, seed: 3 });
    Show {
        name: "hot_plume_box",
        title: "Hot buoyant plume rolls up past a box",
        subtitle: "light hot gas (0.5 x ambient density), mild turbulence forcing, rising beside a fixed box",
        fluid: FluidSystem::new(gpu, c),
        dt: 0.02,
        warm_steps: 0,
        frames: 80,
        steps_per_frame: 2,
        fps: 25,
        look: Look::Mono { albedo: [0.9, 0.64, 0.42] },
        ext_scale: 1.2,
        collider_style: vec![([0.30, 0.45, 0.75], 0.2)],
        cam: Box::new(|_| ([2.9, 1.9, -2.3], [1.05, 1.45, 1.0], 1.0)),
        tweak: sun([-0.55, 0.7, -0.45]),
        exposure: 1.0,
        vol: VolumeSettings::default(),
        hook: None,
        slice: SliceSpec { axis: Axis::Z, frac: 0.5, density: DensityMode::Fraction, density_range: Some((0.0, 1.0)), density_label: "Hot gas fraction", speed_floor: 1.0 },
        solver_label: SOLVER.into(),
    }
}

// (c) ---------------------------------------------------------------------------------------------------------
fn rayleigh_taylor(gpu: &Arc<Gpu>, res: u32) -> Show {
    let dims = [res; 3];
    let w = 1.0;
    let mut c = cfg(dims, w);
    c.ambient_density = 1.0;
    let mut heavy = Species::new("heavy blue", 3.0);
    heavy.extinction = 5.0;
    heavy.colour = [0.06, 0.12, 0.5];
    let mut light = Species::new("light orange", 1.0);
    light.extinction = 3.0;
    light.colour = [1.0, 0.55, 0.14];
    c.species = vec![heavy, light];
    c.boundaries = Boundaries::closed();
    let dx = c.dx;
    let s = FluidSystem::new(gpu, c);
    let tau = TAU;
    // random low modes plus a thin noisy layer
    let mut modes = vec![];
    for i in 0..14 {
        let kx = (hash(i, 1, 0, 5) * 6.0 - 3.0).round();
        let kz = (hash(i, 2, 0, 5) * 6.0 - 3.0).round();
        if kx == 0.0 && kz == 0.0 {
            continue;
        }
        let a = 0.014 / (kx * kx + kz * kz).sqrt();
        modes.push((kx, kz, a, hash(i, 3, 0, 5) * tau));
    }
    let cs: Vec<[f32; 4]> = cells(dims)
        .map(|(_, [x, y, z])| {
            let (px, pz) = ((x as f32 + 0.5) * dx, (z as f32 + 0.5) * dx);
            let mut h = 0.5;
            for (kx, kz, a, ph) in &modes {
                h += a * (tau * (kx * px + kz * pz) + ph).cos();
            }
            h += 0.004 * (fbm([px * 40.0, 3.0, pz * 40.0], 2, 11) - 0.5);
            let y1 = (y as f32 + 1.0) * dx;
            let heavy = ((y1 - h) / dx).clamp(0.0, 1.0);
            [heavy, 1.0 - heavy, 0.0, 0.0]
        })
        .collect();
    s.upload_species(&cs);
    Show {
        name: "rayleigh_taylor",
        title: "Rayleigh\u{2013}Taylor mixing, two fluids",
        subtitle: "heavy dark blue (density 3) over light orange (density 1), closed box, random interface modes, orbiting camera",
        fluid: s,
        dt: 0.005,
        warm_steps: 0,
        frames: 100,
        steps_per_frame: 3,
        fps: 25,
        look: Look::Species { albedo: vec![[0.06, 0.12, 0.5], [1.0, 0.55, 0.14]] },
        ext_scale: 1.0,
        collider_style: vec![],
        cam: Box::new(|p| {
            let a = (-0.55 + 1.2 * p) * 1.0;
            ([0.5 + 2.7 * a.sin(), 1.0, 0.5 - 2.7 * a.cos()], [0.5, 0.45, 0.5], 0.62)
        }),
        tweak: sun([-0.5, 0.8, -0.35]),
        exposure: 1.25,
        vol: VolumeSettings::default(),
        hook: None,
        slice: SliceSpec { axis: Axis::Z, frac: 0.5, density: DensityMode::Rho, density_range: Some((1.0, 3.0)), density_label: "Mixture density  [kg/m\u{00b3}]", speed_floor: 0.5 },
        solver_label: SOLVER.into(),
    }
}

// (d) ---------------------------------------------------------------------------------------------------------
fn gas_pour(gpu: &Arc<Gpu>, res: u32) -> Show {
    let dims = [res, res * 5 / 8, res * 3 / 4];
    let w = 3.2;
    let mut c = cfg(dims, w);
    let dz = dims[2] as f32 * c.dx;
    c.ambient_density = 1.2;
    let mut gas = Species::new("heavy gas", 3.5);
    gas.extinction = 6.0;
    gas.colour = [0.86, 0.78, 0.32];
    c.species = vec![gas];
    c.boundaries = Boundaries { open_lo: [false; 3], open_hi: [true, true, false] };
    let (z0, z1) = (0.3, dz - 0.3);
    let zc = 0.5 * (z0 + z1);
    let zh = 0.5 * (z1 - z0);
    let bx = |cx: f32, cy: f32, hx: f32, hy: f32, cz: f32, hz: f32| Collider::fixed(Shape::Box { center: [cx, cy, cz], half: [hx, hy, hz] });
    // 0 platform, 1 back wall, 2/3 side walls, 4 gate, 5..9 ramp steps, 10..14 pillars
    let top = 0.64;
    let mut cols = vec![
        bx(0.5, top * 0.5, 0.5, top * 0.5, zc, zh),
        bx(0.05, top + 0.3, 0.05, 0.3, zc, zh),
        bx(0.5, top + 0.3, 0.45, 0.3, z0 - 0.05, 0.05),
        bx(0.5, top + 0.3, 0.45, 0.3, z1 + 0.05, 0.05),
        bx(0.97, top + 0.3, 0.05, 0.3, zc, zh),
    ];
    let steps = 5;
    for i in 0..steps {
        let x0 = 1.0 + i as f32 * 0.24;
        let ytop = top * (1.0 - (i as f32 + 1.0) / (steps as f32 + 1.0));
        cols.push(bx(x0 + 0.12, ytop * 0.5, 0.12, ytop * 0.5, zc, zh));
    }
    for k in 0..5 {
        let z = z0 + 0.15 + (zh * 2.0 - 0.3) * k as f32 / 4.0;
        cols.push(Collider::fixed(Shape::Capsule { a: [2.45 + 0.12 * (k % 2) as f32, -0.5, z], b: [2.45 + 0.12 * (k % 2) as f32, 0.95, z], radius: 0.1 }));
    }
    c.colliders = cols;
    c.vorticity = 0.3;
    c.quality.turbulence = Some(Turbulence { strength: 2.0, wavelength: 0.25, octaves: 2, drift: 0.3, species_mask: true, mask_fraction: 0.2, seed: 5 });
    let dx = c.dx;
    let s = FluidSystem::new(gpu, c);
    let (fx0, fx1, fy0, fy1) = (0.1, 0.92, top, top + 0.52);
    let cs: Vec<[f32; 4]> = cells(dims)
        .map(|(_, [x, y, z])| {
            let (px, py, pz) = ((x as f32 + 0.5) * dx, (y as f32 + 0.5) * dx, (z as f32 + 0.5) * dx);
            let inside = px > fx0 && px < fx1 && py > fy0 && py < fy1 && pz > z0 && pz < z1;
            [if inside { 1.0 } else { 0.0 }, 0.0, 0.0, 0.0]
        })
        .collect();
    s.upload_species(&cs);
    Show {
        name: "gas_pour",
        title: "Heavy gas pours from a tank down a ramp",
        subtitle: "tank gate drops, dense gas (3.5 x ambient) spills down a stepped ramp and flows around a row of pillars",
        fluid: s,
        dt: 0.02,
        warm_steps: 0,
        frames: 110,
        steps_per_frame: 2,
        fps: 25,
        look: Look::Mono { albedo: [0.88, 0.8, 0.36] },
        ext_scale: 2.4,
        collider_style: {
            let mut v = vec![([0.55, 0.57, 0.62], 0.1); 5];
            v.extend(vec![([0.62, 0.6, 0.55], 0.05); 5]);
            v.extend(vec![([0.35, 0.5, 0.75], 0.2); 5]);
            v
        },
        cam: Box::new(|p| ([3.6 + 0.0 * p, 1.8, 4.9], [1.7, 0.45, 1.2], 0.8)),
        tweak: sun([-0.35, 0.75, 0.5]),
        exposure: 1.0,
        vol: VolumeSettings::default(),
        hook: Some(Box::new(move |f: &mut FluidSystem, step| {
            if step == 6 {
                f.cfg.colliders[4].kinematic = true;
                f.cfg.colliders[4].velocity = [0.0, -1.5, 0.0];
            }
        })),
        slice: SliceSpec { axis: Axis::Z, frac: 0.5, density: DensityMode::Fraction, density_range: Some((0.0, 1.0)), density_label: "Heavy gas fraction", speed_floor: 1.0 },
        solver_label: SOLVER.into(),
    }
}

// (e) ---------------------------------------------------------------------------------------------------------
fn pillar_wind(gpu: &Arc<Gpu>, res: u32) -> Show {
    let dims = [res, res * 3 / 8, res * 3 / 4];
    let w = 4.0;
    let mut c = cfg(dims, w);
    let (hy, dz) = (dims[1] as f32 * c.dx, dims[2] as f32 * c.dx);
    c.gravity = [0.0; 3];
    let mut smoke = Species::new("smoke", 1.0);
    smoke.extinction = 9.0;
    smoke.colour = [0.95, 0.95, 0.95];
    c.species = vec![smoke];
    c.boundaries = Boundaries { open_lo: [true, false, false], open_hi: [true, true, false] };
    let mut e = vec![Emitter { shape: Shape::Box { center: [0.12, hy * 0.5, dz * 0.5], half: [0.14, hy * 0.5, dz * 0.5] }, species: None, fraction: 0.0, rate: 40.0, velocity: Some([1.6, 0.0, 0.0]) }];
    let columns = 7;
    for k in 0..columns {
        let z = dz * (0.06 + 0.88 * k as f32 / (columns - 1) as f32);
        e.push(Emitter { shape: Shape::Box { center: [0.12, 0.5, z], half: [0.12, 0.32, 0.045] }, species: Some(0), fraction: 1.0, rate: 40.0, velocity: None });
    }
    c.emitters = e;
    let mut col = vec![];
    for i in 0..3 {
        for j in 0..4 {
            let cx = 1.3 + 0.85 * i as f32 + 0.28 * (j % 2) as f32;
            let cz = dz * (0.14 + 0.24 * j as f32);
            col.push(Collider::fixed(Shape::Capsule { a: [cx, -0.3, cz], b: [cx, 1.0, cz], radius: 0.19 }));
        }
    }
    c.colliders = col;
    c.vorticity = 0.2;
        Show {
        name: "pillar_wind",
        title: "Smoke blown through a grid of pillars",
        subtitle: "horizontal inflow 1.6 m/s, open x and top boundaries, smoke curtains split and shed vortices around staggered cylinders",
        fluid: FluidSystem::new(gpu, c),
        dt: 0.02,
        warm_steps: 220,
        frames: 100,
        steps_per_frame: 2,
        fps: 25,
        look: Look::Mono { albedo: [0.95, 0.95, 0.95] },
        ext_scale: 0.7,
        collider_style: vec![([0.22, 0.38, 0.75], 0.2); 12],
        cam: Box::new(|_| ([2.1, 4.4, 4.3], [2.1, 0.2, 1.5], 0.85)),
        tweak: sun_floor([-0.3, 0.8, 0.5], 0.4),
        exposure: 1.0,
        vol: VolumeSettings::default(),
        hook: None,
        slice: SliceSpec { axis: Axis::Y, frac: 0.5, density: DensityMode::Fraction, density_range: Some((0.0, 1.0)), density_label: "Smoke density  [fraction], plan view", speed_floor: 2.0 },
        solver_label: SOLVER.into(),
    }
}

// (f) ---------------------------------------------------------------------------------------------------------
/// Velocity of a thin-core vortex ring (regularised Biot-Savart over a polyline) at point `p`.
fn ring_velocity(p: [f32; 3], centre: [f32; 3], radius: f32, gamma: f32, core: f32, dir: f32, n: usize, ph: f32) -> [f32; 3] {
    // ring in the plane x = centre.x, axis along +x, circulation sign `dir` (ring translates along dir*x)
    let mut v = [0.0f32; 3];
    for k in 0..n {
        let a0 = k as f32 / n as f32 * TAU;
        let a1 = (k as f32 + 1.0) / n as f32 * TAU;
        let am = 0.5 * (a0 + a1);
        let rr = radius * (1.0 + 0.025 * (7.0 * am + ph).cos());
        let pos = [centre[0], centre[1] + rr * am.cos(), centre[2] + rr * am.sin()];
        let dl = [0.0, rr * (a1 - a0) * -am.sin(), rr * (a1 - a0) * am.cos()];
        let r = [p[0] - pos[0], p[1] - pos[1], p[2] - pos[2]];
        let d2 = r[0] * r[0] + r[1] * r[1] + r[2] * r[2] + core * core;
        let inv = gamma * dir / (4.0 * PI * d2 * d2.sqrt());
        v[0] += (dl[1] * r[2] - dl[2] * r[1]) * inv;
        v[1] += (dl[2] * r[0] - dl[0] * r[2]) * inv;
        v[2] += (dl[0] * r[1] - dl[1] * r[0]) * inv;
    }
    v
}

fn vortex_rings(gpu: &Arc<Gpu>, res: u32) -> Show {
    let dims = [res, res * 3 / 4, res * 3 / 4];
    let w = 2.667;
    let mut c = cfg(dims, w);
    c.gravity = [0.0; 3];
    c.ambient_density = 1.0;
    let mut a = Species::new("smoke A", 1.0);
    a.extinction = 11.0;
    a.colour = [0.3, 0.7, 1.0];
    let mut b = Species::new("smoke B", 1.0);
    b.extinction = 11.0;
    b.colour = [1.0, 0.5, 0.15];
    c.species = vec![a, b];
    c.boundaries = Boundaries::all_open();
    c.vorticity = 0.0;
    let dx = c.dx;
    let (ly, lz) = (dims[1] as f32 * dx, dims[2] as f32 * dx);
    let ctr = [w * 0.5, ly * 0.5, lz * 0.5];
    let s = FluidSystem::new(gpu, c);
    let (r_ring, gamma, core, sep) = (0.28f32, 1.5f32, 0.05f32, 0.62f32);
    let ca = [ctr[0] - sep, ctr[1], ctr[2]];
    let cb = [ctr[0] + sep, ctr[1], ctr[2]];
    s.set_velocity(|p| {
        let va = ring_velocity(p, ca, r_ring, gamma, core, 1.0, 96, 0.7);
        let vb = ring_velocity(p, cb, r_ring, gamma, core, -1.0, 96, 2.9);
        [va[0] + vb[0], va[1] + vb[1], va[2] + vb[2]]
    });
    let torus = |p: [f32; 3], c0: [f32; 3], ph: f32| -> f32 {
        let (dy, dz) = (p[1] - c0[1], p[2] - c0[2]);
        let rr = (dy * dy + dz * dz).sqrt();
        let ang = dz.atan2(dy);
        let d = ((rr - r_ring * (1.0 + 0.025 * (7.0 * ang + ph).cos())).powi(2) + (p[0] - c0[0]).powi(2)).sqrt();
        1.0 - smoothstep(0.08, 0.1, d)
    };
    let cs: Vec<[f32; 4]> = cells(dims)
        .map(|(_, [x, y, z])| {
            let p = [(x as f32 + 0.5) * dx, (y as f32 + 0.5) * dx, (z as f32 + 0.5) * dx];
            let n = 0.75 + 0.25 * fbm([p[0] * 12.0, p[1] * 12.0, p[2] * 12.0], 3, 9);
            [torus(p, ca, 0.7) * n, torus(p, cb, 2.9) * n, 0.0, 0.0]
        })
        .collect();
    s.upload_species(&cs);
    Show {
        name: "vortex_rings",
        title: "Two vortex rings collide head-on",
        subtitle: "thin-core rings (circulation 1.5 m\u{00b2}/s, radius 0.28 m) with smoke in the cores, no gravity, open domain",
        fluid: s,
        dt: 0.01,
        warm_steps: 0,
        frames: 72,
        steps_per_frame: 2,
        fps: 25,
        look: Look::Species { albedo: vec![[0.3, 0.7, 1.0], [1.0, 0.5, 0.15]] },
        ext_scale: 1.6,
        collider_style: vec![],
        cam: Box::new(move |p| {
            let a = 0.75 + 0.45 * p;
            ([w * 0.5 + 2.7 * a.sin(), 1.35, lz * 0.5 - 2.7 * a.cos()], [w * 0.5, 0.95, lz * 0.5], 0.75)
        }),
        tweak: sun([-0.45, 0.8, -0.4]),
        exposure: 1.0,
        vol: VolumeSettings::default(),
        hook: None,
        slice: SliceSpec { axis: Axis::Z, frac: 0.5, density: DensityMode::Fraction, density_range: Some((0.0, 1.0)), density_label: "Smoke density  [fraction]", speed_floor: 1.0 },
        solver_label: SOLVER.into(),
    }
}

// (g) ---------------------------------------------------------------------------------------------------------
fn sphere_wake(gpu: &Arc<Gpu>, res: u32) -> Show {
    let dims = [res, res / 2, res * 3 / 4];
    let w = 3.2;
    let mut c = cfg(dims, w);
    let dz = dims[2] as f32 * c.dx;
    c.gravity = [0.0; 3];
    let mut smoke = Species::new("smoke", 1.0);
    smoke.extinction = 2.2;
    smoke.colour = [0.92, 0.92, 0.96];
    c.species = vec![smoke];
    c.boundaries = Boundaries { open_lo: [true, false, true], open_hi: [true, true, true] };
    c.colliders = vec![Collider::moving(Shape::Sphere { center: [0.5, 0.62, dz * 0.5], radius: 0.28 }, [1.3, 0.0, 0.0])];
    c.vorticity = 0.8;
    let dx = c.dx;
    let s = FluidSystem::new(gpu, c);
    let cs: Vec<[f32; 4]> = cells(dims)
        .map(|(_, [x, y, z])| {
            let p = [(x as f32 + 0.5) * dx, (y as f32 + 0.5) * dx, (z as f32 + 0.5) * dx];
            let band = smoothstep(0.3, 0.38, p[1]) * (1.0 - smoothstep(0.86, 0.94, p[1]));
            let n = 0.2 + 0.8 * smoothstep(0.4, 0.6, fbm([p[0] * 1.8, p[1] * 1.8, p[2] * 1.8], 4, 21));
            let fade = smoothstep(0.0, 0.5, p[0]) * (1.0 - smoothstep(dims[0] as f32 * dx - 0.5, dims[0] as f32 * dx, p[0])) * smoothstep(0.0, 0.5, p[2]) * (1.0 - smoothstep(dz - 0.5, dz, p[2]));
            [band * n * fade, 0.0, 0.0, 0.0]
        })
        .collect();
    s.upload_species(&cs);
    Show {
        name: "sphere_wake",
        title: "A sphere dragged through smoke",
        subtitle: "kinematic sphere (1.3 m/s) sweeps a smoke layer and back, open sides, vorticity confinement",
        fluid: s,
        dt: 0.02,
        warm_steps: 0,
        frames: 110,
        steps_per_frame: 2,
        fps: 25,
        look: Look::Mono { albedo: [0.93, 0.93, 0.96] },
        ext_scale: 1.6,
        collider_style: vec![([0.85, 0.28, 0.2], 0.3)],
        cam: Box::new(move |_| ([1.6, 2.4, dz + 1.7], [1.6, 0.4, dz * 0.5], 0.8)),
        tweak: sun_floor([-0.4, 0.75, 0.5], 0.4),
        exposure: 1.0,
        vol: VolumeSettings::default(),
        hook: Some(Box::new(move |f: &mut FluidSystem, _| {
            let c = &mut f.cfg.colliders[0];
            if let Shape::Sphere { center, .. } = c.shape {
                if center[0] > 2.7 {
                    c.velocity = [-1.3, 0.0, 0.0];
                } else if center[0] < 0.5 {
                    c.velocity = [1.3, 0.0, 0.0];
                }
            }
        })),
        slice: SliceSpec { axis: Axis::Z, frac: 0.5, density: DensityMode::Fraction, density_range: Some((0.0, 1.0)), density_label: "Smoke density  [fraction]", speed_floor: 1.0 },
        solver_label: SOLVER.into(),
    }
    .tap(|_| {
        let _ = lerp3([0.0; 3], [1.0; 3], 0.5);
    })
}

trait Tap: Sized {
    fn tap(self, f: impl FnOnce(&Self)) -> Self {
        f(&self);
        self
    }
}
impl Tap for Show {}
