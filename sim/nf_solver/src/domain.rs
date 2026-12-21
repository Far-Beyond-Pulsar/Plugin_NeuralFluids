//! Description of the world: species, colliders, emitters, boundaries (the GPU side packs them for the kernels).

#[derive(Clone, Copy, Debug)]
pub enum Shape {
    Sphere { center: [f32; 3], radius: f32 },
    Box { center: [f32; 3], half: [f32; 3] },
    Capsule { a: [f32; 3], b: [f32; 3], radius: f32 },
}

/// Analytic SDF collider, rasterised each step; the normal velocity of a face it touches is `velocity` (free slip).
#[derive(Clone, Copy, Debug)]
pub struct Collider {
    pub shape: Shape,
    pub velocity: [f32; 3],
    /// move the shape by `velocity * dt` every step
    pub kinematic: bool,
}

impl Collider {
    pub fn fixed(shape: Shape) -> Self {
        Collider { shape, velocity: [0.0; 3], kinematic: false }
    }
    pub fn moving(shape: Shape, velocity: [f32; 3]) -> Self {
        Collider { shape, velocity, kinematic: true }
    }
    pub fn translate(&mut self, d: [f32; 3]) {
        match &mut self.shape {
            Shape::Sphere { center, .. } | Shape::Box { center, .. } => (0..3).for_each(|i| center[i] += d[i]),
            Shape::Capsule { a, b, .. } => (0..3).for_each(|i| {
                a[i] += d[i];
                b[i] += d[i]
            }),
        }
    }
    pub(crate) fn pack(&self) -> [[f32; 4]; 4] {
        let v = self.velocity;
        match self.shape {
            Shape::Sphere { center: c, radius } => [[0.0, radius, 0.0, 0.0], [c[0], c[1], c[2], 0.0], [0.0; 4], [v[0], v[1], v[2], 0.0]],
            Shape::Box { center: c, half: h } => [[1.0, 0.0, 0.0, 0.0], [c[0], c[1], c[2], 0.0], [h[0], h[1], h[2], 0.0], [v[0], v[1], v[2], 0.0]],
            Shape::Capsule { a, b, radius } => {
                [[2.0, radius, 0.0, 0.0], [a[0], a[1], a[2], 0.0], [b[0], b[1], b[2], 0.0], [v[0], v[1], v[2], 0.0]]
            }
        }
    }
}

/// Source of one species (sphere or box), optionally also pushing the velocity.
#[derive(Clone, Copy, Debug)]
pub struct Emitter {
    pub shape: Shape,
    /// species index, `None` = velocity only
    pub species: Option<usize>,
    /// target fraction inside the shape
    pub fraction: f32,
    /// relaxation rate (1/s): `c += (fraction - c) * min(1, rate dt)`
    pub rate: f32,
    pub velocity: Option<[f32; 3]>,
}

impl Emitter {
    pub(crate) fn pack(&self) -> [[f32; 4]; 4] {
        let sp = self.species.map(|s| s as f32).unwrap_or(-1.0);
        let vel = self.velocity.unwrap_or([0.0; 3]);
        let (kind, c, r, h) = match self.shape {
            Shape::Sphere { center, radius } => (0.0, center, radius, [0.0; 3]),
            Shape::Box { center, half } => (1.0, center, 0.0, half),
            Shape::Capsule { .. } => panic!("capsule emitters are not supported"),
        };
        [
            [kind, sp, self.fraction, self.rate],
            [c[0], c[1], c[2], r],
            [h[0], h[1], h[2], if self.velocity.is_some() { 1.0 } else { 0.0 }],
            [vel[0], vel[1], vel[2], 0.0],
        ]
    }
}

#[derive(Clone, Debug)]
pub struct Species {
    pub name: String,
    pub density: f32,
    /// kinematic viscosity, m^2/s
    pub viscosity: f32,
    /// extinction coefficient per unit fraction (1/m)
    pub extinction: f32,
    pub colour: [f32; 3],
    /// exponential decay rate (1/s)
    pub dissipation: f32,
}
impl Species {
    pub fn new(name: &str, density: f32) -> Self {
        Species { name: name.into(), density, viscosity: 0.0, extinction: 1.0, colour: [1.0; 3], dissipation: 0.0 }
    }
}

/// Which sides of the domain are open (Dirichlet `q = 0` beyond the border, free in/outflow); closed sides are walls.
#[derive(Clone, Copy, Debug, Default)]
pub struct Boundaries {
    pub open_lo: [bool; 3],
    pub open_hi: [bool; 3],
}
impl Boundaries {
    pub fn closed() -> Self {
        Self::default()
    }
    pub fn open_top() -> Self {
        Boundaries { open_lo: [false; 3], open_hi: [false, true, false] }
    }
    pub fn all_open() -> Self {
        Boundaries { open_lo: [true; 3], open_hi: [true; 3] }
    }
    pub fn mask(&self) -> u32 {
        let mut m = 0;
        for a in 0..3 {
            if self.open_lo[a] {
                m |= 1 << (2 * a);
            }
            if self.open_hi[a] {
                m |= 1 << (2 * a + 1);
            }
        }
        m
    }
    pub fn any_open(&self) -> bool {
        self.mask() != 0
    }
}
