//! Helpers for writing and describing projection cases (`NFPC`) from real solver states: an Exact-solve
//! reference from raw buffers (used for liquids, whose step cannot be paused at the projection) and the
//! per-case statistics of the dump manifest.
use crate::mac::*;
use crate::projection::*;
use nf_core::Gpu;
use nf_neural::case::Case;

/// `g` holds label, beta, pre-projection velocity and the warm start in `g.q`. Computes D (and masks q), solves
/// with `Exact` for `q_ref`, restores the warm start and writes the case. `proj` must be for `g.dims`.
pub fn dump_with_exact_ref(
    gpu: &Gpu,
    g: &MacBuffers,
    proj: &mut Projection,
    path: &std::path::Path,
) -> std::io::Result<()> {
    let n = g.n_cells();
    let mut enc = gpu.device.create_command_encoder(&Default::default());
    proj.encode_divergence(&mut enc, g);
    gpu.queue.submit([enc.finish()]);
    let q_prev: Vec<f32> = gpu.read(&g.q, n);
    let kind = proj.kind();
    proj.set_kind(ProjectionKind::Exact);
    let mut enc = gpu.device.create_command_encoder(&Default::default());
    proj.encode_solve(&mut enc, g);
    gpu.queue.submit([enc.finish()]);
    let q_ref: Vec<f32> = gpu.read(&g.q, n);
    gpu.upload(&g.q, &q_prev);
    proj.set_kind(kind);
    dump_case(gpu, g, path, Some(&q_prev), Some(&q_ref))
}

#[derive(Clone, Debug, Default)]
pub struct CaseStat {
    pub fluid: usize,
    pub air: usize,
    pub solid: usize,
    pub max_d: f32,
    /// L2 `|A q_ref - D| / |D|` (NaN when there is no reference)
    pub res_ref: f64,
    /// L2 `|A q_prev - D| / |D|` of the warm start
    pub res_prev: f64,
    pub beta_ratio: f32,
}

pub fn case_stat(c: &Case) -> CaseStat {
    let n = c.n();
    let zf = |len: usize| vec![0.0f32; len];
    let (nx, ny, nz) = (c.dims[0], c.dims[1], c.dims[2]);
    let (u, v, w) = (
        zf((nx + 1) * ny * nz),
        zf(nx * (ny + 1) * nz),
        zf(nx * ny * (nz + 1)),
    );
    let dims = [nx as u32, ny as u32, nz as u32];
    let rel = |q: &[f32]| {
        let s = cpu_stats(dims, &c.label, [&c.bx, &c.by, &c.bz], [&u, &v, &w], q, &c.d);
        s.l2_residual / s.l2_d.max(1e-30)
    };
    let mut s = CaseStat::default();
    for i in 0..n {
        match c.label[i] {
            FLUID => {
                s.fluid += 1;
                s.max_d = s.max_d.max(c.d[i].abs());
            }
            AIR => s.air += 1,
            _ => s.solid += 1,
        }
    }
    s.res_ref = if c.has_ref() { rel(&c.q_ref) } else { f64::NAN };
    s.res_prev = rel(&c.q_prev);
    let (mut lo, mut hi) = (f32::MAX, 0.0f32);
    for &b in c.bx.iter().chain(&c.by).chain(&c.bz) {
        if b > 0.0 {
            lo = lo.min(b);
            hi = hi.max(b);
        }
    }
    s.beta_ratio = if hi > 0.0 { hi / lo } else { 1.0 };
    s
}

pub fn manifest_line(
    file: &str,
    source: &str,
    scene: &str,
    step: u64,
    time: f32,
    c: &Case,
) -> String {
    let s = case_stat(c);
    format!(
        "{file}\t{source}\t{scene}\t{}x{}x{}\t{step}\t{time:.4}\t{}\t{}\t{}\t{:.4e}\t{:.3e}\t{:.3e}\t{:.1}",
        c.dims[0], c.dims[1], c.dims[2], s.fluid, s.air, s.solid, s.max_d, s.res_ref, s.res_prev, s.beta_ratio
    )
}

pub const MANIFEST_HEADER: &str = "file\tsource\tscene\tdims\tstep\ttime_s\tfluid\tair\tsolid\tmax_abs_D\trel_res_qref\trel_res_qprev\tbeta_ratio";

// A real path from a headless tool, never a project file (Pulsar: architecture/std-fs-allowed.txt).
#[expect(clippy::disallowed_methods)]
pub fn read_case_file(path: &std::path::Path) -> std::io::Result<Case> {
    nf_neural::dump::read_case(&mut std::io::BufReader::new(std::fs::File::open(path)?))
}
