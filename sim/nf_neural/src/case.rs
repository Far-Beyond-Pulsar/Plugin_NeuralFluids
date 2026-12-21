//! A projection case: labels, face coefficients, divergence, warm start and reference solution.
//! Layout and conventions are those of `DESIGN.md`.

pub const AIR: u32 = 0;
pub const FLUID: u32 = 1;
pub const SOLID: u32 = 2;

#[derive(Clone)]
pub struct Case {
    pub dims: [usize; 3],
    pub label: Vec<u32>,
    pub bx: Vec<f32>,
    pub by: Vec<f32>,
    pub bz: Vec<f32>,
    pub d: Vec<f32>,
    pub q_prev: Vec<f32>,
    /// All NaN when unknown.
    pub q_ref: Vec<f32>,
}

impl Case {
    pub fn n(&self) -> usize {
        self.dims[0] * self.dims[1] * self.dims[2]
    }
    pub fn empty(dims: [usize; 3]) -> Case {
        let [nx, ny, nz] = dims;
        let n = nx * ny * nz;
        Case {
            dims,
            label: vec![FLUID; n],
            bx: vec![0.0; (nx + 1) * ny * nz],
            by: vec![0.0; nx * (ny + 1) * nz],
            bz: vec![0.0; nx * ny * (nz + 1)],
            d: vec![0.0; n],
            q_prev: vec![0.0; n],
            q_ref: vec![f32::NAN; n],
        }
    }
    #[inline]
    pub fn ci(&self, x: usize, y: usize, z: usize) -> usize {
        x + self.dims[0] * (y + self.dims[1] * z)
    }
    pub fn has_ref(&self) -> bool {
        self.q_ref.iter().all(|v| v.is_finite())
    }
}

#[inline]
pub fn ui(d: [usize; 3], x: usize, y: usize, z: usize) -> usize {
    x + (d[0] + 1) * (y + d[1] * z)
}
#[inline]
pub fn vi(d: [usize; 3], x: usize, y: usize, z: usize) -> usize {
    x + d[0] * (y + (d[1] + 1) * z)
}
#[inline]
pub fn wi(d: [usize; 3], x: usize, y: usize, z: usize) -> usize {
    x + d[0] * (y + d[1] * z)
}
