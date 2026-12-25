//! Hero-resolution scenes for the visual-validation cycle (`nf_final/examples/liquid_hero.rs`). Same `Scene` type as
//! `scenes.rs`; each scene sets its own particles per cell and sub-step count (see `info.dt`, `info.steps_per_frame`).
//! Domains are 1.3 to 3.2 m wide; the cell size is 1 to 2 cm, so a 1 cm sheet is below one cell: the renderer's
//! mean-position surface and the particle density (8 to 16 per cell) carry the thin features, not the grid.
use crate::scenes::{Scene, SceneInfo};
use crate::*;
use nf_core::Gpu;
use std::sync::Arc;

pub fn names() -> &'static [&'static str] {
    &[
        "hero_ball_splash",
        "hero_dam_pillars_ramp",
        "hero_grate_pour",
        "hero_waterfall_rocks",
        "hero_slosh_tank",
        "hero_wave_column",
        "hero_layers",
    ]
}

pub fn build(gpu: &Arc<Gpu>, name: &str, scale: f32) -> Scene {
    match name {
        "hero_ball_splash" => ball_splash(gpu, scale),
        "hero_dam_pillars_ramp" => dam_pillars_ramp(gpu, scale),
        "hero_grate_pour" => grate_pour(gpu, scale),
        "hero_waterfall_rocks" => waterfall_rocks(gpu, scale),
        "hero_slosh_tank" => slosh_tank(gpu, scale),
        "hero_wave_column" => wave_column(gpu, scale),
        "hero_layers" => layers(gpu, scale),
        _ => panic!("unknown hero scene {name}"),
    }
}

const STONE: [f32; 3] = [0.30, 0.29, 0.27];
const DARK: [f32; 3] = [0.15, 0.15, 0.17];
const RED: [f32; 3] = [0.70, 0.17, 0.11];
const WOOD: [f32; 3] = [0.42, 0.26, 0.12];

fn cfg(width: f32, cells: [u32; 3], scale: f32, ppc: u32) -> LiquidConfig {
    let s = |v: u32| ((v as f32 * scale).round() as u32).max(8);
    let dims = [s(cells[0]), s(cells[1]), s(cells[2])];
    let mut c = LiquidConfig::new(dims, width / dims[0] as f32);
    c.substeps = Substeps::Fixed(3);
    c.particles_per_cell = ppc;
    c.seed_jitter = 0.3;
    c.flip_ratio = 0.95;
    c
}

/// `dt` = one simulation step; a frame is `steps` of them.
fn info(
    name: &'static str,
    dt: f32,
    steps: u32,
    frames: u32,
    eye: [f32; 3],
    target: [f32; 3],
    colours: Vec<[f32; 3]>,
) -> SceneInfo {
    SceneInfo {
        name,
        dt,
        steps_per_frame: steps,
        frames,
        eye,
        target,
        fov: 0.75,
        sun_dir: [0.45, 0.8, -0.4],
        tank_walls: false,
        collider_colours: colours,
        kernel: 2.6,
    }
}

fn done(
    sys: LiquidSystem,
    info: SceneInfo,
    driver: Option<Box<dyn FnMut(&mut LiquidSystem, f32)>>,
) -> Scene {
    Scene { sys, info, driver }
}

/// A small ball falls into a shallow pool at ~4 m/s: crown, rebound jet, ripples. 16 particles per cell on 1 cm cells.
pub fn ball_splash(gpu: &Arc<Gpu>, scale: f32) -> Scene {
    let mut c = cfg(1.0, [100, 80, 64], scale, 27);
    let d = c.domain();
    let r = 0.1;
    let pool = 0.26;
    c.colliders = vec![Collider::moving(
        Shape::Sphere {
            center: [d[0] * 0.5, pool + 0.22, d[2] * 0.5],
            radius: r,
        },
        [0.0, -4.0, 0.0],
    )];
    c.capacity = (c.dims[0] as u64 * (pool / c.dx) as u64 * c.dims[2] as u64 * 27 + 400_000) as u32;
    let mut sys = LiquidSystem::new(gpu, c);
    sys.seed_box([0.0; 3], [d[0], pool, d[2]], 0, [0.0; 3]);
    let dt = 1.0 / 180.0;
    let mut vy = -4.0f32;
    let driver: Box<dyn FnMut(&mut LiquidSystem, f32)> = Box::new(move |s, _t| {
        let y = match s.cfg.colliders[0].shape {
            Shape::Sphere { center, .. } => center[1],
            _ => 0.0,
        };
        vy -= 9.81 * dt;
        if y < pool + r {
            vy *= 1.0 - 1.2 * dt;
        }
        if y <= r + 0.01 && vy < 0.0 {
            vy = 0.0;
        }
        s.cfg.colliders[0].velocity = [0.0, vy, 0.0];
    });
    let mut i = info(
        "hero_ball_splash",
        dt,
        3,
        100,
        [0.5, 0.78, -0.95],
        [0.5, 0.3, 0.32],
        vec![RED],
    );
    i.kernel = 2.4;
    done(sys, i, Some(driver))
}

/// A dam breaks through a field of pillars and runs up a ramp.
pub fn dam_pillars_ramp(gpu: &Arc<Gpu>, scale: f32) -> Scene {
    let mut c = cfg(3.2, [160, 56, 64], scale, 27);
    let d = c.domain();
    let mut cols = vec![];
    let mut colours = vec![];
    // staggered field of round pillars
    for (k, x) in [1.0f32, 1.35].iter().enumerate() {
        let n = if k == 0 { 4 } else { 3 };
        for j in 0..n {
            let z = if k == 0 {
                0.2 + 0.3 * j as f32
            } else {
                0.35 + 0.3 * j as f32
            };
            cols.push(Collider::fixed(Shape::Capsule {
                a: [*x, -0.1, z],
                b: [*x, 0.7, z],
                radius: 0.07,
            }));
            colours.push(STONE);
        }
    }
    // ramp: a few rising wedges as stacked boxes
    for k in 0..8 {
        let x0 = 2.0 + 0.125 * k as f32;
        let h = 0.045 * (k + 1) as f32;
        cols.push(Collider::fixed(Shape::Box {
            center: [x0 + 0.0625, h * 0.5, d[2] * 0.5],
            half: [0.0625, h * 0.5, d[2] * 0.5],
        }));
        colours.push(DARK);
    }
    c.colliders = cols;
    c.capacity = 6_000_000;
    let mut sys = LiquidSystem::new(gpu, c);
    sys.seed_box([0.0; 3], [0.55, 0.62, d[2]], 0, [0.0; 3]);
    let i = info(
        "hero_dam_pillars_ramp",
        1.0 / 120.0,
        3,
        100,
        [1.55, 1.1, -1.9],
        [1.5, 0.22, 0.6],
        colours,
    );
    done(sys, i, None)
}

/// Water poured through a grating of bars into a pool below.
pub fn grate_pour(gpu: &Arc<Gpu>, scale: f32) -> Scene {
    let mut c = cfg(1.28, [96, 80, 64], scale, 27);
    let d = c.domain();
    let gy = 0.5;
    let mut cols = vec![];
    let mut colours = vec![];
    for k in 0..7 {
        let z = 0.1 + 0.075 * k as f32;
        cols.push(Collider::fixed(Shape::Box {
            center: [0.40, gy, z],
            half: [0.3, 0.02, 0.015],
        }));
        colours.push(DARK);
    }
    c.colliders = cols;
    let mut e = LiquidEmitter::stream(
        [0.40, d[1] - 0.05, d[2] * 0.5],
        [0.0, -1.0, 0.0],
        0.1,
        2.0,
        0,
        c.dx,
        c.particles_per_cell,
    );
    e.stop = 1.5;
    c.emitters = vec![e];
    c.capacity = 6_000_000;
    let mut sys = LiquidSystem::new(gpu, c);
    sys.seed_box([0.0; 3], [d[0], 0.07, d[2]], 0, [0.0; 3]);
    let i = info(
        "hero_grate_pour",
        1.0 / 150.0,
        4,
        100,
        [0.9, 0.62, -1.0],
        [0.55, 0.32, 0.32],
        colours,
    );
    done(sys, i, None)
}

/// A waterfall over sphere rocks into a pool.
pub fn waterfall_rocks(gpu: &Arc<Gpu>, scale: f32) -> Scene {
    let mut c = cfg(2.0, [128, 80, 64], scale, 27);
    let d = c.domain();
    c.colliders = vec![
        Collider::fixed(Shape::Sphere {
            center: [0.50, 0.62, d[2] * 0.5],
            radius: 0.16,
        }),
        Collider::fixed(Shape::Sphere {
            center: [0.72, 0.42, d[2] * 0.5 - 0.06],
            radius: 0.15,
        }),
        Collider::fixed(Shape::Sphere {
            center: [0.93, 0.27, d[2] * 0.5 + 0.05],
            radius: 0.14,
        }),
        Collider::fixed(Shape::Sphere {
            center: [0.60, 0.30, d[2] * 0.5 + 0.2],
            radius: 0.12,
        }),
    ];
    let mut e = LiquidEmitter::stream(
        [0.47, d[1] - 0.06, d[2] * 0.5],
        [0.0, -1.0, 0.0],
        0.09,
        1.5,
        0,
        c.dx,
        c.particles_per_cell,
    );
    e.stop = 2.5;
    c.emitters = vec![e];
    c.capacity = 6_000_000;
    let mut sys = LiquidSystem::new(gpu, c);
    sys.seed_box([0.0; 3], [d[0], 0.2, d[2]], 0, [0.0; 3]);
    let i = info(
        "hero_waterfall_rocks",
        1.0 / 150.0,
        5,
        100,
        [1.1, 0.7, -1.55],
        [0.85, 0.34, 0.5],
        vec![STONE, STONE, STONE, STONE],
    );
    done(sys, i, None)
}

/// Water sloshing in a tank, with static spheres in the way.
pub fn slosh_tank(gpu: &Arc<Gpu>, scale: f32) -> Scene {
    let mut c = cfg(1.6, [128, 64, 48], scale, 27);
    let d = c.domain();
    c.colliders = vec![
        Collider::fixed(Shape::Sphere {
            center: [0.55, 0.30, d[2] * 0.4],
            radius: 0.14,
        }),
        Collider::fixed(Shape::Sphere {
            center: [0.95, 0.38, d[2] * 0.62],
            radius: 0.12,
        }),
        Collider::fixed(Shape::Sphere {
            center: [0.78, 0.12, d[2] * 0.5],
            radius: 0.1,
        }),
    ];
    c.capacity = 6_000_000;
    let mut sys = LiquidSystem::new(gpu, c);
    // tilted free surface: high on the left, low on the right
    let top = d[1];
    sys.seed_sdf([0.0; 3], [d[0], top, d[2]], 0, [0.0; 3], |p| {
        p[1] - (0.50 - 0.28 * p[0] / d[0])
    });
    let i = info(
        "hero_slosh_tank",
        1.0 / 150.0,
        5,
        100,
        [0.8, 0.8, -1.25],
        [0.8, 0.28, 0.24],
        vec![RED, WOOD, STONE],
    );
    done(sys, i, None)
}

/// A wave runs down a shallow channel and wraps around a round column.
pub fn wave_column(gpu: &Arc<Gpu>, scale: f32) -> Scene {
    let mut c = cfg(3.2, [160, 48, 48], scale, 27);
    let d = c.domain();
    c.colliders = vec![
        Collider::fixed(Shape::Capsule {
            a: [1.7, -0.1, d[2] * 0.5],
            b: [1.7, 0.9, d[2] * 0.5],
            radius: 0.2,
        }),
        Collider::fixed(Shape::Capsule {
            a: [2.5, -0.1, d[2] * 0.3],
            b: [2.5, 0.9, d[2] * 0.3],
            radius: 0.09,
        }),
    ];
    c.capacity = 6_000_000;
    let mut sys = LiquidSystem::new(gpu, c);
    sys.seed_box([0.0; 3], [d[0], 0.08, d[2]], 0, [0.0; 3]);
    sys.seed_box([0.0; 3], [0.55, 0.62, d[2]], 0, [0.0; 3]);
    let i = info(
        "hero_wave_column",
        1.0 / 120.0,
        4,
        100,
        [1.5, 0.95, -1.7],
        [1.6, 0.2, 0.45],
        vec![STONE, STONE],
    );
    done(sys, i, None)
}

/// Honey, water and oil in layers, stirred by a falling ball.
pub fn layers(gpu: &Arc<Gpu>, scale: f32) -> Scene {
    let mut c = cfg(1.2, [96, 64, 48], scale, 27);
    let d = c.domain();
    c.species = vec![
        LiquidSpecies::water(),
        LiquidSpecies::honey(),
        LiquidSpecies::oil(),
    ];
    c.ref_density = Some(1000.0);
    let r = 0.09;
    c.colliders = vec![Collider::moving(
        Shape::Sphere {
            center: [0.5, 0.78, d[2] * 0.5],
            radius: r,
        },
        [0.0, -2.0, 0.0],
    )];
    c.capacity = 6_000_000;
    let mut sys = LiquidSystem::new(gpu, c);
    sys.seed_box([0.0; 3], [d[0], 0.14, d[2]], 1, [0.0; 3]);
    sys.seed_box([0.0, 0.14, 0.0], [d[0], 0.30, d[2]], 0, [0.0; 3]);
    sys.seed_box([0.0, 0.30, 0.0], [d[0], 0.44, d[2]], 2, [0.0; 3]);
    let dt = 1.0 / 150.0;
    let mut vy = -2.0f32;
    let driver: Box<dyn FnMut(&mut LiquidSystem, f32)> = Box::new(move |s, _t| {
        let y = match s.cfg.colliders[0].shape {
            Shape::Sphere { center, .. } => center[1],
            _ => 0.0,
        };
        vy -= 9.81 * dt;
        if y < 0.44 + r {
            vy *= 1.0 - 1.2 * dt;
        }
        if y <= 0.16 + r && vy < 0.0 {
            vy = 0.0;
        }
        s.cfg.colliders[0].velocity = [0.0, vy, 0.0];
    });
    let i = info(
        "hero_layers",
        dt,
        4,
        100,
        [0.6, 0.85, -0.9],
        [0.6, 0.2, 0.24],
        vec![RED],
    );
    done(sys, i, Some(driver))
}
