#![allow(dead_code)]
use nf_core::Gpu;
use nf_solver::kernels::Pipes;
use nf_solver::*;
use std::sync::{Arc, OnceLock};

static G: OnceLock<Option<Arc<Gpu>>> = OnceLock::new();
static P: OnceLock<Option<Arc<Pipes>>> = OnceLock::new();

/// Shared headless device, `None` (test skips) when the machine has no adapter.
pub fn gpu() -> Option<Arc<Gpu>> {
    G.get_or_init(|| Gpu::new()).clone()
}
pub fn pipes() -> Option<Arc<Pipes>> {
    let g = gpu()?;
    P.get_or_init(|| Some(Pipes::new(&g))).clone()
}

pub struct Lcg(pub u64);
impl Lcg {
    pub fn next(&mut self) -> f32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((self.0 >> 40) as f32) / (1u64 << 24) as f32
    }
}

/// Build a projection case: `rho(x,y,z) <= 0` marks a SOLID cell, otherwise the density; `open` = [lo x,hi x,lo y,hi y,lo z,hi z].
/// Velocity random (amplitude `amp`), zero on wall faces.
pub fn make_case(
    gpu: &Arc<Gpu>,
    dims: [u32; 3],
    rho: impl Fn(usize, usize, usize) -> f32,
    open: [bool; 6],
    amp: f32,
    seed: u64,
) -> MacBuffers {
    let [nx, ny, nz] = dims.map(|d| d as usize);
    let mut g = MacBuffers::new(gpu, dims);
    let n = nx * ny * nz;
    let ci = |x: usize, y: usize, z: usize| x + nx * (y + ny * z);
    let mut r = vec![0.0f32; n];
    let mut lab = vec![FLUID; n];
    for z in 0..nz {
        for y in 0..ny {
            for x in 0..nx {
                let v = rho(x, y, z);
                r[ci(x, y, z)] = v;
                if v <= 0.0 {
                    lab[ci(x, y, z)] = SOLID;
                }
            }
        }
    }
    let fc = face_counts(dims);
    let mut rng = Lcg(seed);
    let mut bs: [Vec<f32>; 3] = [vec![0.0; fc[0]], vec![0.0; fc[1]], vec![0.0; fc[2]]];
    let mut vs: [Vec<f32>; 3] = [vec![0.0; fc[0]], vec![0.0; fc[1]], vec![0.0; fc[2]]];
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
                    if c[a] == 0 || c[a] == d[a] {
                        let mut cc = c;
                        if c[a] == d[a] {
                            cc[a] -= 1;
                        }
                        let o = open[2 * a + (c[a] == d[a]) as usize];
                        let rr = r[ci(cc[0], cc[1], cc[2])];
                        if o && rr > 0.0 {
                            beta = 1.0 / rr;
                        }
                    } else {
                        let mut lo = c;
                        lo[a] -= 1;
                        let (ra, rb) = (r[ci(lo[0], lo[1], lo[2])], r[ci(c[0], c[1], c[2])]);
                        if ra > 0.0 && rb > 0.0 {
                            beta = 1.0 / (0.5 * (ra + rb));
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
    gpu.upload(&g.label, &lab);
    gpu.upload(&g.bx, &bs[0]);
    gpu.upload(&g.by, &bs[1]);
    gpu.upload(&g.bz, &bs[2]);
    gpu.upload(&g.u, &vs[0]);
    gpu.upload(&g.v, &vs[1]);
    gpu.upload(&g.w, &vs[2]);
    g.singular = !open.iter().any(|&o| o);
    g
}

/// Run `kind` once (divergence + solve + gradient) in one encoder and return the stats.
pub fn project(gpu: &Arc<Gpu>, g: &MacBuffers, kind: ProjectionKind) -> ProjectionStats {
    let mut p = Projection::with_pipes(gpu, &pipes().unwrap(), g.dims, kind);
    let mut enc = gpu.device.create_command_encoder(&Default::default());
    p.encode(&mut enc, g).unwrap();
    gpu.queue.submit([enc.finish()]);
    p.residual(g)
}
