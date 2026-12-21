//! (8) Multigrid convergence per cycle at 64^3: constant, layered 1:100, checkerboard 1:100 (8-cell blocks) with V and W cycles.
//! Same cases and measurement as `nf_solver/tests/{projection,quality}.rs` (random velocity, open top, zero warm start).
use crate::*;
use nf_solver::kernels::Pipes;
use nf_solver::*;
use std::sync::Arc;

struct Lcg(u64);
impl Lcg {
    fn next(&mut self) -> f32 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((self.0 >> 40) as f32) / (1u64 << 24) as f32
    }
}

/// Copy of `nf_solver/tests/common::make_case`.
fn make_case(gpu: &Arc<Gpu>, dims: [u32; 3], rho: impl Fn(usize, usize, usize) -> f32, open: [bool; 6], amp: f32, seed: u64) -> MacBuffers {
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
                    vs[a][fi] = if beta > 0.0 { amp * (rng.next() - 0.5) } else { 0.0 };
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

/// Residual L2 norms: [|D|, after 1 cycle, ..., after 7].
fn norms(gpu: &Arc<Gpu>, rho: &dyn Fn(usize, usize, usize) -> f32, dims: [u32; 3], tuning: ProjectionTuning) -> Vec<f64> {
    let open = [false, false, false, true, false, false];
    let g = make_case(gpu, dims, |x, y, z| rho(x, y, z), open, 1.0, 11);
    let pipes = Pipes::shared(gpu);
    let mut p = Projection::with_pipes(gpu, &pipes, dims, ProjectionKind::Exact);
    p.coarse_damp = 1.0;
    let mut enc = gpu.device.create_command_encoder(&Default::default());
    p.encode_divergence(&mut enc, &g);
    gpu.queue.submit([enc.finish()]);
    let n = g.n_cells();
    let mut v = vec![p.residual(&g).l2_d];
    p.set_tuning(tuning);
    for k in 1..=7u32 {
        gpu.upload(&g.q, &vec![0.0f32; n]);
        p.set_kind(ProjectionKind::Multigrid { vcycles: k, pre: 2, post: 2 });
        let mut enc = gpu.device.create_command_encoder(&Default::default());
        p.encode_solve(&mut enc, &g);
        gpu.queue.submit([enc.finish()]);
        v.push(p.residual(&g).l2_residual);
    }
    v
}

pub fn run(gpu: &Arc<Gpu>) {
    let mut csv = Csv::new("mg_convergence", gpu);
    csv.comment("mg_convergence: 64^3, open top, random velocity (amplitude 1, seed 11), zero warm start, `k` cycles V(2,2) from q = 0, relative L2 residual |Aq-D|/|D| after k = 0..7 cycles (f32 floor near 1e-6); cycle = V or W on the first 1 / 2 coarse levels (ProjectionTuning::cycle). `factor` = geometric mean per cycle over cycles 1..m, stopping before the f32 floor.");
    let dims = [64u32, 64, 64];
    type Rho = Box<dyn Fn(usize, usize, usize) -> f32>;
    let cases: Vec<(&str, Rho)> = vec![
        ("constant", Box::new(|_, _, _| 1.0)),
        ("layered 1:100", Box::new(|_, y, _| if y < 20 { 100.0 } else { 1.0 })),
        ("checkerboard 1:100", Box::new(|x, y, z| if ((x / 8) + (y / 8) + (z / 8)) % 2 == 0 { 100.0 } else { 1.0 })),
    ];
    let cycles: Vec<(&str, ProjectionTuning)> = vec![
        ("V-cycle", ProjectionTuning::default()),
        ("W-cycle (1 level)", ProjectionTuning { cycle: CycleKind::W { levels: 1 }, ..Default::default() }),
        ("W-cycle (2 levels)", ProjectionTuning { cycle: CycleKind::W { levels: 2 }, ..Default::default() }),
    ];
    let (ub, _) = quiet(gpu, "mg");
    for (cn, rho) in &cases {
        for (yn, t) in &cycles {
            // constant: V and W1 only; layered: V and W1; checkerboard: all three
            if *cn != "checkerboard 1:100" && yn.contains("2 levels") {
                continue;
            }
            let v = norms(gpu, rho.as_ref(), dims, t.clone());
            let scene = format!("{cn}, {yn}");
            let m = (1..v.len()).take_while(|&k| v[k] > 1e-5 * v[0]).last().unwrap_or(2).max(2);
            let factor = (v[m] / v[1]).powf(1.0 / (m - 1) as f64);
            for (k, r) in v.iter().enumerate() {
                let var = format!("c{k}");
                csv.row("mg_convergence", &scene, &var, "cycle", k as f64, "");
                csv.row("mg_convergence", &scene, &var, "residual_rel", r / v[0], "|Aq-D|/|D|");
            }
            csv.row("mg_factor", &scene, "asymptotic", "factor", factor, "residual ratio per cycle");
            eprintln!("{scene:42} factor {factor:.3}  residuals {}", v.iter().map(|x| format!("{:.1e}", x / v[0])).collect::<Vec<_>>().join(" "));
        }
    }
    csv.util("mg_convergence", "all", "all", ub, gpu_util(2));
    csv.save();
}
