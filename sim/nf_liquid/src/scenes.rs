//! Demonstration scenes. Each returns a ready `LiquidSystem` (seeded, with emitters and colliders) plus what a viewer
//! needs (step size, frame count, camera, colours); a scene with a scripted collider has a driver called before every step.
//! Units are metres and seconds; the simulation step is `1/120 s` with 2 sub-steps.
use crate::*;
use nf_core::Gpu;
use std::sync::Arc;

pub struct SceneInfo {
    pub name: &'static str,
    /// simulation step (seconds); `steps_per_frame` steps make one output frame
    pub dt: f32,
    pub steps_per_frame: u32,
    pub frames: u32,
    pub eye: [f32; 3],
    pub target: [f32; 3],
    pub fov: f32,
    pub sun_dir: [f32; 3],
    /// the renderer draws glass-less tank walls (left, right, back) around the domain
    pub tank_walls: bool,
    /// colour of every simulation collider (same order as `LiquidConfig::colliders`)
    pub collider_colours: Vec<[f32; 3]>,
    /// splat kernel radius in particle spacings for the renderer
    pub kernel: f32,
}

pub struct Scene {
    pub sys: LiquidSystem,
    pub info: SceneInfo,
    pub(crate) driver: Option<Box<dyn FnMut(&mut LiquidSystem, f32)>>,
}

impl Scene {
    /// One simulation step (runs the scripted driver first).
    pub fn step(&mut self) {
        let t = self.sys.time;
        if let Some(d) = self.driver.as_mut() {
            d(&mut self.sys, t);
        }
        self.sys.step(self.info.dt);
    }
    /// Like `step`, returns the GPU milliseconds of the step (timestamps; blocks until it is done).
    pub fn step_timed(&mut self) -> f64 {
        let t = self.sys.time;
        if let Some(d) = self.driver.as_mut() {
            d(&mut self.sys, t);
        }
        self.sys.step_timed(self.info.dt)
    }
    /// One output frame.
    pub fn frame(&mut self) {
        for _ in 0..self.info.steps_per_frame {
            self.step();
        }
    }
}

pub fn names() -> &'static [&'static str] {
    &[
        "dam_column_box",
        "pour_ball_tank",
        "slosh_steps",
        "dam_pillars_ramp",
        "ball_splash",
        "water_honey_pour",
    ]
}

pub fn build(gpu: &Arc<Gpu>, name: &str, scale: f32) -> Scene {
    match name {
        "dam_column_box" => dam_column_box(gpu, scale),
        "pour_ball_tank" => pour_ball_tank(gpu, scale),
        "slosh_steps" => slosh_steps(gpu, scale),
        "dam_pillars_ramp" => dam_pillars_ramp(gpu, scale),
        "ball_splash" => ball_splash(gpu, scale),
        "water_honey_pour" => water_honey_pour(gpu, scale),
        _ => panic!("unknown scene {name}"),
    }
}

fn cfg(width: f32, cells: [u32; 3], scale: f32) -> LiquidConfig {
    let s = |v: u32| ((v as f32 * scale).round() as u32).max(8);
    let dims = [s(cells[0]), s(cells[1]), s(cells[2])];
    let mut c = LiquidConfig::new(dims, width / dims[0] as f32);
    c.substeps = Substeps::Fixed(2);
    c
}

fn info(
    name: &'static str,
    frames: u32,
    eye: [f32; 3],
    target: [f32; 3],
    colours: Vec<[f32; 3]>,
) -> SceneInfo {
    SceneInfo {
        name,
        dt: 1.0 / 120.0,
        steps_per_frame: 6,
        frames,
        eye,
        target,
        fov: 0.8,
        sun_dir: [0.5, 0.8, -0.45],
        tank_walls: true,
        collider_colours: colours,
        kernel: 2.8,
    }
}

const STONE: [f32; 3] = [0.62, 0.60, 0.56];
const RED: [f32; 3] = [0.85, 0.25, 0.18];
const BLUE: [f32; 3] = [0.25, 0.4, 0.8];

fn cap(c: &LiquidConfig, extra: u64) -> u32 {
    let n = c.dims[0] as u64 * c.dims[1] as u64 * c.dims[2] as u64 * 8 / 3;
    (n + extra).min(12_000_000) as u32
}

/// A dam of water released against a round column and a box.
pub fn dam_column_box(gpu: &Arc<Gpu>, scale: f32) -> Scene {
    let mut c = cfg(2.4, [96, 48, 48], scale);
    let dx = c.dx;
    let d = c.domain();
    c.colliders = vec![
        Collider::fixed(Shape::Capsule {
            a: [1.2, -0.1, 0.45],
            b: [1.2, 0.75, 0.45],
            radius: 0.13,
        }),
        Collider::fixed(Shape::Box {
            center: [1.85, 0.17, 0.78],
            half: [0.2, 0.17, 0.2],
        }),
    ];
    c.capacity = cap(&c, 0);
    let mut sys = LiquidSystem::new(gpu, c);
    sys.seed_box([0.0; 3], [0.7, 0.8, d[2]], 0, [0.0; 3]);
    let _ = dx;
    let mut i = info(
        "dam_column_box",
        50,
        [1.2, 1.0, -2.1],
        [1.2, 0.25, 0.6],
        vec![STONE, RED],
    );
    i.frames = 50;
    Scene {
        sys,
        info: i,
        driver: None,
    }
}

/// Water poured from a nozzle into a tank with a ball in it.
pub fn pour_ball_tank(gpu: &Arc<Gpu>, scale: f32) -> Scene {
    let mut c = cfg(1.2, [80, 64, 40], scale);
    let d = c.domain();
    c.colliders = vec![Collider::fixed(Shape::Sphere {
        center: [0.62, 0.2, 0.3],
        radius: 0.2,
    })];
    let mut e = LiquidEmitter::stream(
        [0.42, d[1] - 0.06, 0.3],
        [0.0, -1.0, 0.0],
        0.07,
        2.6,
        0,
        c.dx,
        c.particles_per_cell,
    );
    e.start = 0.0;
    e.stop = 2.6;
    c.emitters = vec![e];
    c.capacity = cap(&c, 0).max(2_500_000);
    let sys = LiquidSystem::new(gpu, c);
    let mut i = info(
        "pour_ball_tank",
        50,
        [0.55, 0.75, -1.65],
        [0.6, 0.38, 0.3],
        vec![RED],
    );
    i.steps_per_frame = 6;
    Scene {
        sys,
        info: i,
        driver: None,
    }
}

/// A wave released from a column of water runs over steps.
pub fn slosh_steps(gpu: &Arc<Gpu>, scale: f32) -> Scene {
    let mut c = cfg(2.4, [96, 40, 32], scale);
    let d = c.domain();
    c.colliders = vec![
        Collider::fixed(Shape::Box {
            center: [1.5, 0.08, d[2] * 0.5],
            half: [0.2, 0.08, d[2] * 0.5],
        }),
        Collider::fixed(Shape::Box {
            center: [1.9, 0.16, d[2] * 0.5],
            half: [0.2, 0.16, d[2] * 0.5],
        }),
        Collider::fixed(Shape::Box {
            center: [2.3, 0.26, d[2] * 0.5],
            half: [0.2, 0.26, d[2] * 0.5],
        }),
    ];
    c.capacity = cap(&c, 0);
    let mut sys = LiquidSystem::new(gpu, c);
    sys.seed_box([0.0; 3], [1.0, 0.5, d[2]], 0, [0.0; 3]);
    sys.seed_box([1.0, 0.0, 0.0], [1.3, 0.08, d[2]], 0, [0.0; 3]);
    let i = info(
        "slosh_steps",
        50,
        [1.3, 0.9, -1.55],
        [1.2, 0.2, 0.4],
        vec![STONE; 3],
    );
    Scene {
        sys,
        info: i,
        driver: None,
    }
}

/// A dam breaking through a row of pillars and up a stepped ramp.
pub fn dam_pillars_ramp(gpu: &Arc<Gpu>, scale: f32) -> Scene {
    let mut c = cfg(2.8, [112, 40, 40], scale);
    let d = c.domain();
    let mut cols = vec![];
    let mut colours = vec![];
    for k in 0..5 {
        let z = 0.14 + 0.18 * k as f32 + 0.0;
        cols.push(Collider::fixed(Shape::Capsule {
            a: [1.0, -0.1, z],
            b: [1.0, 0.45, z],
            radius: 0.06,
        }));
        colours.push(STONE);
    }
    for k in 0..8 {
        let x0 = 1.7 + 0.12 * k as f32;
        let h = 0.04 * (k + 1) as f32;
        cols.push(Collider::fixed(Shape::Box {
            center: [x0 + 0.06, h * 0.5, d[2] * 0.5],
            half: [0.06, h * 0.5, d[2] * 0.5],
        }));
        colours.push(BLUE);
    }
    c.colliders = cols;
    c.capacity = cap(&c, 0);
    let mut sys = LiquidSystem::new(gpu, c);
    sys.seed_box([0.0; 3], [0.55, 0.7, d[2]], 0, [0.0; 3]);
    let i = info(
        "dam_pillars_ramp",
        50,
        [1.5, 0.95, -1.7],
        [1.35, 0.2, 0.4],
        colours,
    );
    Scene {
        sys,
        info: i,
        driver: None,
    }
}

/// A ball dropped into a pool: a moving collider (its velocity is set by the scene's driver).
pub fn ball_splash(gpu: &Arc<Gpu>, scale: f32) -> Scene {
    let mut c = cfg(1.6, [64, 64, 40], scale);
    let d = c.domain();
    let r = 0.17;
    c.colliders = vec![Collider::moving(
        Shape::Sphere {
            center: [d[0] * 0.5, 1.3, d[2] * 0.5],
            radius: r,
        },
        [0.0, -0.5, 0.0],
    )];
    c.capacity = cap(&c, 0);
    let mut sys = LiquidSystem::new(gpu, c);
    sys.seed_box([0.0; 3], [d[0], 0.4, d[2]], 0, [0.0; 3]);
    let mut vy = -0.5f32;
    let driver: Box<dyn FnMut(&mut LiquidSystem, f32)> = Box::new(move |s, _t| {
        let dt = 1.0 / 120.0;
        let y = match s.cfg.colliders[0].shape {
            Shape::Sphere { center, .. } => center[1],
            _ => 0.0,
        };
        vy -= 9.81 * dt;
        if y < 0.4 + r {
            vy *= 1.0 - 0.8 * dt; // water drag
        }
        if y <= r + 0.02 && vy < 0.0 {
            vy = 0.0;
        }
        s.cfg.colliders[0].velocity = [0.0, vy, 0.0];
    });
    let mut i = info(
        "ball_splash",
        50,
        [0.8, 0.7, -1.6],
        [0.8, 0.45, 0.4],
        vec![RED],
    );
    i.steps_per_frame = 5;
    Scene {
        sys,
        info: i,
        driver: Some(driver),
    }
}

/// Water and honey poured together: the honey (heavier, viscous) sinks and piles up under the water.
pub fn water_honey_pour(gpu: &Arc<Gpu>, scale: f32) -> Scene {
    let mut c = cfg(1.2, [80, 56, 40], scale);
    let d = c.domain();
    c.species = vec![LiquidSpecies::water(), LiquidSpecies::honey()];
    c.ref_density = Some(1000.0);
    let mut w = LiquidEmitter::stream(
        [0.35, d[1] - 0.06, 0.3],
        [0.0, -1.0, 0.0],
        0.06,
        2.4,
        0,
        c.dx,
        c.particles_per_cell,
    );
    w.stop = 2.6;
    let mut h = LiquidEmitter::stream(
        [0.85, d[1] - 0.06, 0.3],
        [0.0, -1.0, 0.0],
        0.05,
        2.0,
        1,
        c.dx,
        c.particles_per_cell,
    );
    h.stop = 2.6;
    c.emitters = vec![w, h];
    c.capacity = cap(&c, 0).max(2_500_000);
    let sys = LiquidSystem::new(gpu, c);
    let i = info(
        "water_honey_pour",
        50,
        [0.6, 0.65, -1.45],
        [0.6, 0.3, 0.3],
        vec![],
    );
    Scene {
        sys,
        info: i,
        driver: None,
    }
}
