//! Description of a liquid: species, emitters, colliders, boundaries and the solver settings.
pub use nf_solver::{Boundaries, Collider, ProjectionKind, Shape};

/// One liquid. Density is in kg/m^3 (only ratios matter), viscosity is the kinematic viscosity in m^2/s.
#[derive(Clone, Debug)]
pub struct LiquidSpecies {
    pub name: String,
    pub density: f32,
    pub viscosity: f32,
    /// in-scatter colour per metre for the renderer (a hint, the simulation does not read it)
    pub colour: [f32; 3],
    /// Beer-Lambert absorption per channel, 1/m (renderer hint)
    pub absorption: [f32; 3],
}

impl LiquidSpecies {
    pub fn water() -> Self {
        LiquidSpecies {
            name: "water".into(),
            density: 1000.0,
            viscosity: 0.0,
            colour: [0.012, 0.045, 0.07],
            absorption: [1.1, 0.28, 0.1],
        }
    }
    pub fn honey() -> Self {
        LiquidSpecies {
            name: "honey".into(),
            density: 1400.0,
            viscosity: 0.25,
            colour: [0.20, 0.10, 0.015],
            absorption: [2.0, 5.5, 14.0],
        }
    }
    pub fn oil() -> Self {
        LiquidSpecies {
            name: "oil".into(),
            density: 800.0,
            viscosity: 0.002,
            colour: [0.10, 0.08, 0.01],
            absorption: [0.4, 0.9, 4.0],
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub enum EmitterShape {
    /// particles appear uniformly inside the sphere
    Sphere {
        centre: [f32; 3],
        radius: f32,
    },
    Box {
        centre: [f32; 3],
        half: [f32; 3],
    },
    /// a round nozzle: particles appear on a disc facing along `velocity`, spread along the distance the stream
    /// travels in one sub-step, so the stream is continuous
    Nozzle {
        centre: [f32; 3],
        radius: f32,
    },
}

#[derive(Clone, Debug)]
pub struct LiquidEmitter {
    pub shape: EmitterShape,
    pub species: usize,
    /// particles per second
    pub rate: f32,
    pub velocity: [f32; 3],
    /// random velocity spread as a fraction of `|velocity|`
    pub jitter: f32,
    pub start: f32,
    pub stop: f32,
}

impl LiquidEmitter {
    /// A nozzle emitting a stream of `speed` m/s along `dir` whose particle rate matches the volume flux
    /// `pi r^2 speed` at `ppc` particles per cell of size `dx` (so the stream is as dense as a seeded pool).
    pub fn stream(
        centre: [f32; 3],
        dir: [f32; 3],
        radius: f32,
        speed: f32,
        species: usize,
        dx: f32,
        ppc: u32,
    ) -> Self {
        let l = (dir[0] * dir[0] + dir[1] * dir[1] + dir[2] * dir[2]).sqrt();
        let v = [dir[0] / l * speed, dir[1] / l * speed, dir[2] / l * speed];
        let rate = std::f32::consts::PI * radius * radius * speed * ppc as f32 / (dx * dx * dx);
        LiquidEmitter {
            shape: EmitterShape::Nozzle { centre, radius },
            species,
            rate,
            velocity: v,
            jitter: 0.02,
            start: 0.0,
            stop: f32::INFINITY,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Substeps {
    /// always `n` sub-steps (no readback at all, deterministic)
    Fixed(u32),
    /// `ceil(umax dt / (cfl dx))` clamped to `1..=max`, with `umax` read back one step late (non-blocking)
    Adaptive { cfl: f32, max: u32 },
}

#[derive(Clone, Debug)]
pub struct LiquidConfig {
    pub dims: [u32; 3],
    pub dx: f32,
    pub species: Vec<LiquidSpecies>,
    /// reference density of the projection (`beta = ref / rho`); `None` = density of species 0
    pub ref_density: Option<f32>,
    pub gravity: [f32; 3],
    pub boundaries: Boundaries,
    pub colliders: Vec<Collider>,
    pub emitters: Vec<LiquidEmitter>,
    /// 1 = pure FLIP, 0 = pure PIC
    pub flip_ratio: f32,
    pub particles_per_cell: u32,
    /// particle slots (the pool)
    pub capacity: u32,
    pub substeps: Substeps,
    pub projection: ProjectionKind,
    /// factor on the multigrid coarse-grid correction (1 = plain V-cycle; with the free-surface labels of this crate 1 converges best)
    pub coarse_damp: f32,
    /// Jacobi iterations of the implicit viscosity per sub-step (rounded up to even); only run when a species has `viscosity > 0`
    pub viscosity_iters: u32,
    /// strength of the density correction (fraction of a cell a particle is moved per unit over-density gradient); 0 = off
    pub density_correction: f32,
    /// normalised density above which the correction pushes (1 = the seeded density)
    pub density_threshold: f32,
    /// how many cells of velocity extrapolation into the air
    pub extrapolation_layers: u32,
    /// particles stay this many cells away from a collider surface
    pub collider_margin: f32,
    /// colliders the system's table holds (rounded up to a multiple of 32; more are dropped, in order)
    pub max_colliders: u32,
    /// Coulomb friction of colliders and walls (0 = free slip)
    pub friction: f32,
    pub max_speed: f32,
    pub seed: u64,
    /// seeding jitter inside a sub-cell lattice slot (1 = uniform random, 0 = lattice centres)
    pub seed_jitter: f32,
}

impl LiquidConfig {
    pub fn new(dims: [u32; 3], dx: f32) -> Self {
        let n = dims[0] as u64 * dims[1] as u64 * dims[2] as u64;
        LiquidConfig {
            dims,
            dx,
            species: vec![LiquidSpecies::water()],
            ref_density: None,
            gravity: [0.0, -9.81, 0.0],
            boundaries: Boundaries::closed(),
            colliders: vec![],
            emitters: vec![],
            flip_ratio: 0.97,
            particles_per_cell: 8,
            capacity: (n * 8 / 2).min(8_000_000) as u32,
            substeps: Substeps::Fixed(2),
            projection: ProjectionKind::Multigrid {
                vcycles: 2,
                pre: 2,
                post: 2,
            },
            coarse_damp: 1.0,
            viscosity_iters: 20,
            density_correction: 0.25,
            density_threshold: 1.25,
            extrapolation_layers: 3,
            collider_margin: 0.6,
            max_colliders: nf_solver::DEFAULT_MAX_COLLIDERS,
            friction: 0.0,
            max_speed: 40.0,
            seed: 1,
            seed_jitter: 1.0,
        }
    }
    pub fn rho_ref(&self) -> f32 {
        self.ref_density.unwrap_or(self.species[0].density)
    }
    pub fn domain(&self) -> [f32; 3] {
        [
            self.dims[0] as f32 * self.dx,
            self.dims[1] as f32 * self.dx,
            self.dims[2] as f32 * self.dx,
        ]
    }
}

/// CPU signed distance of a collider shape (seeding, tests).
pub fn shape_sdf(s: &Shape, x: [f32; 3]) -> f32 {
    let sub = |a: [f32; 3], b: [f32; 3]| [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
    let len = |a: [f32; 3]| (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt();
    match *s {
        Shape::Sphere { center, radius } => len(sub(x, center)) - radius,
        Shape::Box { center, half } => {
            let q = [
                (x[0] - center[0]).abs() - half[0],
                (x[1] - center[1]).abs() - half[1],
                (x[2] - center[2]).abs() - half[2],
            ];
            len([q[0].max(0.0), q[1].max(0.0), q[2].max(0.0)]) + q[0].max(q[1]).max(q[2]).min(0.0)
        }
        Shape::Capsule { a, b, radius } => {
            let pa = sub(x, a);
            let ba = sub(b, a);
            let h = ((pa[0] * ba[0] + pa[1] * ba[1] + pa[2] * ba[2])
                / (ba[0] * ba[0] + ba[1] * ba[1] + ba[2] * ba[2]).max(1e-12))
            .clamp(0.0, 1.0);
            len([pa[0] - ba[0] * h, pa[1] - ba[1] * h, pa[2] - ba[2] * h]) - radius
        }
    }
}
