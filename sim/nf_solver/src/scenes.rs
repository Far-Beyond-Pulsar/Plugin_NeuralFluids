//! Demonstration scenes (each returns a ready `FluidSystem`; the suggested `dt` and duration are in `SceneInfo`).
//! Units are metres / seconds, `dx = domain width / dims[0]`.
use crate::domain::*;
use crate::fluid::*;
use crate::projection::ProjectionKind;
use nf_core::Gpu;
use std::sync::Arc;

pub struct SceneInfo {
    pub name: &'static str,
    pub dt: f32,
    pub duration: f32,
    /// speed at the top of the colour ramp for the velocity images
    pub vmax: f32,
}

fn cfg(dims: [u32; 3], width: f32) -> FluidConfig {
    FluidConfig::new(dims, width / dims[0] as f32)
}
fn mg() -> ProjectionKind {
    ProjectionKind::Multigrid {
        vcycles: 2,
        pre: 2,
        post: 2,
    }
}
fn ext(w: f32, d: [f32; 3], l: [f32; 3]) -> (f32, [f32; 3], [f32; 3]) {
    let _ = (d, l);
    (w, d, l)
}

/// Smoke from a floor emitter rising (hot, light smoke) around a sphere obstacle in its path.
pub fn smoke_plume(gpu: &Arc<Gpu>, dims: [u32; 3]) -> FluidSystem {
    let w = 2.0;
    let mut c = cfg(dims, w);
    let (cx, cz) = (w * 0.5, dims[2] as f32 * c.dx * 0.5);
    c.ambient_density = 1.2;
    let mut smoke = Species::new("smoke", 0.9);
    smoke.extinction = 6.0;
    smoke.colour = [0.92, 0.92, 0.95];
    smoke.dissipation = 0.05;
    c.species = vec![smoke];
    c.boundaries = Boundaries {
        open_lo: [true, false, true],
        open_hi: [true, true, true],
    };
    c.emitters = vec![Emitter {
        shape: Shape::Sphere {
            center: [cx - 0.1, 0.18, cz],
            radius: 0.2,
        },
        species: Some(0),
        fraction: 1.0,
        rate: 20.0,
        velocity: Some([0.0, 0.8, 0.0]),
    }];
    c.colliders = vec![Collider::fixed(Shape::Sphere {
        center: [cx + 0.15, 1.1, cz],
        radius: 0.25,
    })];
    c.vorticity = 0.4;
    c.projection = mg();
    FluidSystem::new(gpu, c)
}

/// A hot, very light gas plume (density 0.25 of the ambient) rising and mushrooming.
pub fn hot_plume(gpu: &Arc<Gpu>, dims: [u32; 3]) -> FluidSystem {
    let w = 2.0;
    let mut c = cfg(dims, w);
    let cz = dims[2] as f32 * c.dx * 0.5;
    c.ambient_density = 1.2;
    let mut hot = Species::new("hot gas", 0.3);
    hot.extinction = 8.0;
    hot.colour = [1.0, 0.55, 0.15];
    hot.dissipation = 0.25;
    c.species = vec![hot];
    c.boundaries = Boundaries {
        open_lo: [true, false, true],
        open_hi: [true, true, true],
    };
    c.emitters = vec![Emitter {
        shape: Shape::Sphere {
            center: [w * 0.5, 0.3, cz],
            radius: 0.3,
        },
        species: Some(0),
        fraction: 1.0,
        rate: 4.0,
        velocity: None,
    }];
    c.vorticity = 1.2;
    c.projection = mg();
    FluidSystem::new(gpu, c)
}

/// Two-fluid Rayleigh-Taylor: dense fluid (density 3) over the ambient (1), interface seeded with a few modes.
pub fn rayleigh_taylor(gpu: &Arc<Gpu>, dims: [u32; 3]) -> FluidSystem {
    let w = 1.0;
    let mut c = cfg(dims, w);
    let mut heavy = Species::new("dense", 3.0);
    heavy.colour = [0.25, 0.55, 1.0];
    heavy.extinction = 4.0;
    c.species = vec![heavy];
    c.projection = mg();
    let (dx, ny) = (c.dx, dims[1]);
    let s = FluidSystem::new(gpu, c);
    let h_mid = ny as f32 * dx * 0.5;
    let modes = [
        (1.0, 0.0, 0.012, 0.3),
        (2.0, 1.0, 0.010, 1.7),
        (3.0, 2.0, 0.008, 4.1),
        (1.0, 3.0, 0.009, 2.2),
        (4.0, 1.0, 0.006, 0.4),
    ];
    let n = s.n_cells();
    let cs: Vec<[f32; 4]> = (0..n)
        .map(|i| {
            let (x, y, z) = (
                i % dims[0] as usize,
                (i / dims[0] as usize) % ny as usize,
                i / (dims[0] * ny) as usize,
            );
            let (px, pz) = ((x as f32 + 0.5) * dx, (z as f32 + 0.5) * dx);
            let tau = 2.0 * std::f32::consts::PI;
            let mut h = h_mid;
            for (kx, kz, a, ph) in modes {
                h += a * (tau * (kx * px + kz * pz) / w + ph).cos();
            }
            let y1 = (y as f32 + 1.0) * dx;
            [((y1 - h) / dx).clamp(0.0, 1.0), 0.0, 0.0, 0.0]
        })
        .collect();
    s.upload_species(&cs);
    s
}

/// Heavy gas (density 3) pouring from a high ledge down onto a box and a stepped ramp, in an open-top pit.
pub fn gas_pour(gpu: &Arc<Gpu>, dims: [u32; 3]) -> FluidSystem {
    let w = 3.0;
    let mut c = cfg(dims, w);
    let dz = dims[2] as f32 * c.dx;
    c.ambient_density = 1.2;
    let mut gas = Species::new("heavy gas", 3.0);
    gas.colour = [0.4, 0.9, 0.35];
    gas.extinction = 5.0;
    c.species = vec![gas];
    c.boundaries = Boundaries::open_top();
    c.emitters = vec![Emitter {
        shape: Shape::Box {
            center: [0.25, 1.75, dz * 0.5],
            half: [0.2, 0.1, dz * 0.4],
        },
        species: Some(0),
        fraction: 1.0,
        rate: 15.0,
        velocity: Some([0.4, 0.0, 0.0]),
    }];
    let hz = dz * 0.5;
    let b = |cx: f32, cy: f32, hx: f32, hy: f32| {
        Collider::fixed(Shape::Box {
            center: [cx, cy, hz],
            half: [hx, hy, hz * 1.01],
        })
    };
    c.colliders = vec![
        b(0.30, 1.40, 0.35, 0.05), // ledge under the source
        b(1.35, 0.35, 0.18, 0.35), // box
        b(2.20, 0.10, 0.12, 0.10), // ramp steps
        b(2.38, 0.22, 0.12, 0.22),
        b(2.56, 0.34, 0.12, 0.34),
        b(2.74, 0.46, 0.12, 0.46),
        b(2.92, 0.58, 0.12, 0.58),
    ];
    c.vorticity = 0.2;
    c.projection = mg();
    FluidSystem::new(gpu, c)
}

/// Hill's spherical vortex ring (translation speed U, radius a), smoke filled, in open space.
pub fn vortex_ring(gpu: &Arc<Gpu>, dims: [u32; 3]) -> FluidSystem {
    let w = 2.0;
    let mut c = cfg(dims, w);
    c.gravity = [0.0; 3];
    c.ambient_density = 1.0;
    let mut smoke = Species::new("smoke", 1.0);
    smoke.colour = [0.9, 0.9, 1.0];
    smoke.extinction = 6.0;
    c.species = vec![smoke];
    c.boundaries = Boundaries::all_open();
    c.vorticity = 0.0;
    c.projection = mg();
    let dx = c.dx;
    let s = FluidSystem::new(gpu, c);
    let (u0, a) = (1.0f32, 0.3f32);
    let ctr = [dims[0] as f32 * dx * 0.5, 0.55, dims[2] as f32 * dx * 0.5];
    s.set_velocity(|p| {
        let (rx, ry, rz) = (p[0] - ctr[0], p[1] - ctr[1], p[2] - ctr[2]);
        let rho = (rx * rx + rz * rz).sqrt().max(1e-6);
        let z = ry;
        let s2 = rho * rho + z * z;
        let sn = s2.sqrt();
        let (uz, ur) = if sn < a {
            (
                1.5 * u0 / (a * a) * (a * a - 2.0 * rho * rho - z * z) + u0,
                1.5 * u0 / (a * a) * rho * z,
            )
        } else {
            (
                u0 * a.powi(3) / sn.powi(3) - 1.5 * u0 * a.powi(3) * rho * rho / sn.powi(5),
                1.5 * u0 * a.powi(3) * rho * z / sn.powi(5),
            )
        };
        [ur * rx / rho, uz, ur * rz / rho]
    });
    let n = s.n_cells();
    let cs: Vec<[f32; 4]> = (0..n)
        .map(|i| {
            let (x, y, z) = (
                i % dims[0] as usize,
                (i / dims[0] as usize) % dims[1] as usize,
                i / (dims[0] * dims[1]) as usize,
            );
            let p = [
                (x as f32 + 0.5) * dx - ctr[0],
                (y as f32 + 0.5) * dx - ctr[1],
                (z as f32 + 0.5) * dx - ctr[2],
            ];
            let r = (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt();
            [((a - r) / dx + 0.5).clamp(0.0, 1.0), 0.0, 0.0, 0.0]
        })
        .collect();
    s.upload_species(&cs);
    s
}

/// A wind (2 m/s) carrying smoke stripes through a 3x3 grid of square pillars (open in x, closed elsewhere).
pub fn pillars(gpu: &Arc<Gpu>, dims: [u32; 3]) -> FluidSystem {
    let w = 4.0;
    let mut c = cfg(dims, w);
    let (hy, dz) = (dims[1] as f32 * c.dx, dims[2] as f32 * c.dx);
    c.gravity = [0.0; 3];
    let mut smoke = Species::new("smoke", 1.0);
    smoke.colour = [0.95, 0.95, 0.95];
    smoke.extinction = 6.0;
    c.species = vec![smoke];
    c.boundaries = Boundaries {
        open_lo: [true, false, false],
        open_hi: [true, false, false],
    };
    let mut e = vec![Emitter {
        shape: Shape::Box {
            center: [0.1, hy * 0.5, dz * 0.5],
            half: [0.12, hy * 0.5, dz * 0.5],
        },
        species: None,
        fraction: 0.0,
        rate: 40.0,
        velocity: Some([2.0, 0.0, 0.0]),
    }];
    for k in 0..4 {
        let cy = hy * (0.14 + 0.24 * k as f32);
        e.push(Emitter {
            shape: Shape::Box {
                center: [0.1, cy, dz * 0.5],
                half: [0.1, hy * 0.04, dz * 0.5],
            },
            species: Some(0),
            fraction: 1.0,
            rate: 40.0,
            velocity: None,
        });
    }
    c.emitters = e;
    let mut col = vec![];
    for i in 0..3 {
        for j in 0..3 {
            let (cx, cz) = (
                1.2 + 0.9 * i as f32 + 0.15 * j as f32,
                dz * (0.2 + 0.3 * j as f32),
            );
            col.push(Collider::fixed(Shape::Box {
                center: [cx, hy * 0.5, cz],
                half: [0.16, hy, 0.16],
            }));
        }
    }
    c.colliders = col;
    c.vorticity = 0.2;
    c.projection = mg();
    let _ = ext;
    FluidSystem::new(gpu, c)
}

/// Every scene with its suggested time step and duration at the given resolution scale (1 = 48x96x48 style).
pub fn all(gpu: &Arc<Gpu>, s: u32) -> Vec<(SceneInfo, FluidSystem)> {
    vec![
        (
            SceneInfo {
                name: "smoke_plume",
                dt: 0.02,
                duration: 4.0,
                vmax: 2.0,
            },
            smoke_plume(gpu, [48 * s, 96 * s, 48 * s]),
        ),
        (
            SceneInfo {
                name: "hot_plume",
                dt: 0.02,
                duration: 4.0,
                vmax: 3.0,
            },
            hot_plume(gpu, [48 * s, 96 * s, 48 * s]),
        ),
        (
            SceneInfo {
                name: "rayleigh_taylor",
                dt: 0.005,
                duration: 1.2,
                vmax: 1.0,
            },
            rayleigh_taylor(gpu, [48 * s, 96 * s, 48 * s]),
        ),
        (
            SceneInfo {
                name: "gas_pour",
                dt: 0.02,
                duration: 4.0,
                vmax: 2.5,
            },
            gas_pour(gpu, [96 * s, 64 * s, 8 * s]),
        ),
        (
            SceneInfo {
                name: "vortex_ring",
                dt: 0.02,
                duration: 3.0,
                vmax: 2.0,
            },
            vortex_ring(gpu, [48 * s, 72 * s, 48 * s]),
        ),
        (
            SceneInfo {
                name: "pillars",
                dt: 0.02,
                duration: 3.0,
                vmax: 4.0,
            },
            pillars(gpu, [96 * s, 32 * s, 32 * s]),
        ),
    ]
}
