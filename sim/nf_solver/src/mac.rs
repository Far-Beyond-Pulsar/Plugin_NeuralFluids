//! GPU buffers of one MAC grid (DESIGN.md conventions) and the labels / face coefficients builders' storage.
use nf_core::Gpu;
use std::sync::Arc;
use wgpu::Buffer;

pub const AIR: u32 = 0;
pub const FLUID: u32 = 1;
pub const SOLID: u32 = 2;

pub struct MacBuffers {
    pub dims: [u32; 3],
    pub u: Buffer,
    pub v: Buffer,
    pub w: Buffer,
    pub bx: Buffer,
    pub by: Buffer,
    pub bz: Buffer,
    pub label: Buffer,
    /// per cell: 0, or 1 + index of the collider covering the cell
    pub solid: Buffer,
    /// warm start in, solution out (units of velocity: q = -dt/dx p, see `Projection`)
    pub q: Buffer,
    /// right-hand side D = sum of signed face velocities, written by the projection
    pub d: Buffer,
    // scratch (Jacobi / CG vectors)
    pub tmp: Buffer,
    pub r: Buffer,
    pub z: Buffer,
    pub pd: Buffer,
    pub ap: Buffer,
    pub zold: Buffer,
    /// no AIR cell and every domain side closed: A is singular, D and q are mean-subtracted
    pub singular: bool,
}

pub fn face_counts(d: [u32; 3]) -> [usize; 3] {
    let (x, y, z) = (d[0] as usize, d[1] as usize, d[2] as usize);
    [(x + 1) * y * z, x * (y + 1) * z, x * y * (z + 1)]
}

impl MacBuffers {
    pub fn new(gpu: &Arc<Gpu>, dims: [u32; 3]) -> MacBuffers {
        let n = (dims[0] * dims[1] * dims[2]) as u64;
        let fc = face_counts(dims);
        let b = |l: &str, c: u64| gpu.storage(l, c * 4);
        MacBuffers {
            dims,
            u: b("u", fc[0] as u64),
            v: b("v", fc[1] as u64),
            w: b("w", fc[2] as u64),
            bx: b("bx", fc[0] as u64),
            by: b("by", fc[1] as u64),
            bz: b("bz", fc[2] as u64),
            label: b("label", n),
            solid: b("solid", n),
            q: b("q", n),
            d: b("d", n),
            tmp: b("tmp", n),
            r: b("r", n),
            z: b("z", n),
            pd: b("pd", n),
            ap: b("ap", n),
            zold: b("zold", n),
            singular: true,
        }
    }
    pub fn n_cells(&self) -> usize {
        (self.dims[0] * self.dims[1] * self.dims[2]) as usize
    }
    pub fn face_counts(&self) -> [usize; 3] {
        face_counts(self.dims)
    }
}
