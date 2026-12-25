//! Deterministic synthetic projection cases: random divergent velocity fields (smooth + multi-scale),
//! solids, density fields up to 1:1000 in beta, free surfaces, open/closed borders, warm starts.
use crate::case::{ui, vi, wi, Case, AIR, FLUID, SOLID};
use crate::operator::{Operator, Precond};
use crate::rng::Rng;

#[derive(Clone, Debug)]
pub struct GenConfig {
    pub dims: [usize; 3],
    /// Fixed density ratio (max rho / min rho); `None` draws `10^U(0, max_log10_ratio)` (15% uniform density).
    pub force_ratio: Option<f32>,
    pub max_log10_ratio: f32,
    /// Probability that a case has at least one open border side.
    pub p_open: f32,
    /// Probability of a free surface (height field and/or bubbles).
    pub p_surface: f32,
    /// Probability of having solids.
    pub p_solids: f32,
    /// Solids may carry a velocity.
    pub obstacle_velocity: bool,
    /// Probability that the warm start is zero.
    pub p_zero_warm: f32,
    /// Warm start = alpha * q_ref + smooth noise: alpha range and the noise amplitude range (fraction of rms q_ref).
    pub warm_alpha: (f32, f32),
    pub warm_noise: (f32, f32),
    /// Compute `q_ref` with CG (otherwise NaN).
    pub solve: bool,
}

impl GenConfig {
    pub fn train(dims: [usize; 3]) -> Self {
        GenConfig {
            dims,
            force_ratio: None,
            max_log10_ratio: 3.0,
            p_open: 0.3,
            p_surface: 0.4,
            p_solids: 0.5,
            obstacle_velocity: true,
            p_zero_warm: 0.5,
            warm_alpha: (0.3, 1.2),
            warm_noise: (0.05, 0.5),
            solve: true,
        }
    }
}

pub struct Mac {
    pub u: Vec<f32>,
    pub v: Vec<f32>,
    pub w: Vec<f32>,
}

pub struct Generated {
    pub case: Case,
    pub mac: Mac,
    /// CG iterations / true relative residual of the reference solve (0 when not solved).
    pub ref_iters: usize,
    pub ref_res: f64,
}

/// Sum of random plane waves (scalar field, roughly zero mean, unit-ish amplitude).
struct Modes {
    k: Vec<[f32; 3]>,
    ph: Vec<f32>,
    a: Vec<f32>,
}

impl Modes {
    fn new(rng: &mut Rng, count: usize, lambda_min: f32, lambda_max: f32) -> Modes {
        let (mut k, mut ph, mut a) = (vec![], vec![], vec![]);
        for _ in 0..count {
            let lam = (lambda_min.ln() + rng.f32() * (lambda_max.ln() - lambda_min.ln())).exp();
            let (mut dx, mut dy, mut dz) = (rng.normal(), rng.normal(), rng.normal());
            let l = (dx * dx + dy * dy + dz * dz).sqrt().max(1e-6);
            dx /= l;
            dy /= l;
            dz /= l;
            let kk = std::f32::consts::TAU / lam;
            k.push([dx * kk, dy * kk, dz * kk]);
            ph.push(rng.f32() * std::f32::consts::TAU);
            a.push(rng.normal() * lam.powf(0.6) / (count as f32).sqrt());
        }
        Modes { k, ph, a }
    }
    fn eval(&self, p: [f32; 3]) -> f32 {
        let mut s = 0.0;
        for i in 0..self.k.len() {
            s += self.a[i]
                * (self.k[i][0] * p[0] + self.k[i][1] * p[1] + self.k[i][2] * p[2] + self.ph[i])
                    .cos();
        }
        s
    }
}

struct Blob {
    c: [f32; 3],
    sigma: f32,
    amp: [f32; 3],
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

fn smoothstep01(x: f32) -> f32 {
    let t = x.clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Density `t in [0, 1]` field (rho = ratio^t).
fn density_t(rng: &mut Rng, dims: [usize; 3]) -> Box<dyn Fn([f32; 3]) -> f32> {
    let n = dims[0].max(dims[1]).max(dims[2]) as f32;
    match rng.below(5) {
        0 => Box::new(|_| 0.0),
        1 | 2 => {
            let sharp = rng.chance(0.5);
            let k = 1 + rng.below(4);
            let blobs: Vec<([f32; 3], f32, f32)> = (0..k)
                .map(|_| {
                    (
                        [
                            rng.f32() * dims[0] as f32,
                            rng.f32() * dims[1] as f32,
                            rng.f32() * dims[2] as f32,
                        ],
                        rng.range(0.08, 0.35) * n,
                        rng.range(0.6, 1.2),
                    )
                })
                .collect();
            let soft = rng.range(0.05, 0.4);
            Box::new(move |p| {
                let mut s = 0.0;
                for (c, sg, a) in &blobs {
                    let r2 = (p[0] - c[0]).powi(2) + (p[1] - c[1]).powi(2) + (p[2] - c[2]).powi(2);
                    s += a * (-r2 / (2.0 * sg * sg)).exp();
                }
                if sharp {
                    smoothstep01((s - 0.5) / soft * 0.5 + 0.5)
                } else {
                    s.clamp(0.0, 1.0)
                }
            })
        }
        3 => {
            let axis = if rng.chance(0.7) { 1 } else { rng.below(3) };
            let layers = 1 + rng.below(3);
            let len = dims[axis] as f32;
            let mut cuts: Vec<f32> = (0..layers).map(|_| rng.range(0.15, 0.85) * len).collect();
            cuts.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let mut levels = vec![if rng.chance(0.5) { 0.0 } else { rng.f32() }];
            for _ in 0..layers {
                levels.push(if rng.chance(0.6) {
                    (levels.last().unwrap() < &0.5) as u8 as f32
                } else {
                    rng.f32()
                });
            }
            let width = if rng.chance(0.5) {
                0.25
            } else {
                rng.range(0.5, 5.0)
            };
            Box::new(move |p| {
                let s = p[axis];
                let mut t = levels[0];
                for (k, c) in cuts.iter().enumerate() {
                    t += (levels[k + 1] - levels[k]) * sigmoid((s - c) / width);
                }
                t.clamp(0.0, 1.0)
            })
        }
        _ => {
            let m = Modes::new(rng, 10, 0.2 * n, 0.9 * n);
            let sharp = rng.range(1.0, 25.0);
            let off = rng.range(-0.3, 0.3);
            Box::new(move |p| sigmoid(sharp * (m.eval(p) * 0.8 + off)))
        }
    }
}

/// Labels, per-cell solid id (0 none) and open-side flags.
fn make_labels(rng: &mut Rng, cfg: &GenConfig) -> (Vec<u32>, Vec<u8>, [bool; 6]) {
    let [nx, ny, nz] = cfg.dims;
    let n = nx * ny * nz;
    let mut label = vec![FLUID; n];
    let mut solid_id = vec![0u8; n];
    let idx = |x: usize, y: usize, z: usize| x + nx * (y + ny * z);
    let f = [nx as f32, ny as f32, nz as f32];
    if rng.chance(cfg.p_surface) {
        let mode = rng.below(3); // 0 height field, 1 bubbles, 2 both
        if mode != 1 {
            let m = Modes::new(rng, 6, 0.25 * f[0], 1.2 * f[0]);
            let base = rng.range(0.3, 0.8) * f[1];
            let amp = rng.range(0.0, 0.2) * f[1];
            for z in 0..nz {
                for y in 0..ny {
                    for x in 0..nx {
                        let h = base + amp * m.eval([x as f32, 0.0, z as f32]);
                        if y as f32 + 0.5 > h {
                            label[idx(x, y, z)] = AIR;
                        }
                    }
                }
            }
        }
        if mode != 0 {
            for _ in 0..1 + rng.below(3) {
                let c = [rng.f32() * f[0], rng.f32() * f[1], rng.f32() * f[2]];
                let r = rng.range(0.06, 0.2) * f[0];
                for z in 0..nz {
                    for y in 0..ny {
                        for x in 0..nx {
                            let d2 = (x as f32 + 0.5 - c[0]).powi(2)
                                + (y as f32 + 0.5 - c[1]).powi(2)
                                + (z as f32 + 0.5 - c[2]).powi(2);
                            if d2 < r * r {
                                label[idx(x, y, z)] = AIR;
                            }
                        }
                    }
                }
            }
        }
    }
    if rng.chance(cfg.p_solids) {
        let count = 1 + rng.below(3);
        for s in 0..count {
            let c = [rng.f32() * f[0], rng.f32() * f[1], rng.f32() * f[2]];
            let sphere = rng.chance(0.5);
            let half = [
                rng.range(0.06, 0.25) * f[0],
                rng.range(0.06, 0.25) * f[1],
                rng.range(0.06, 0.25) * f[2],
            ];
            for z in 0..nz {
                for y in 0..ny {
                    for x in 0..nx {
                        let p = [
                            x as f32 + 0.5 - c[0],
                            y as f32 + 0.5 - c[1],
                            z as f32 + 0.5 - c[2],
                        ];
                        let inside = if sphere {
                            (p[0] / half[0]).powi(2)
                                + (p[1] / half[1]).powi(2)
                                + (p[2] / half[2]).powi(2)
                                < 1.0
                        } else {
                            p[0].abs() < half[0] && p[1].abs() < half[1] && p[2].abs() < half[2]
                        };
                        if inside {
                            label[idx(x, y, z)] = SOLID;
                            solid_id[idx(x, y, z)] = s as u8 + 1;
                        }
                    }
                }
            }
        }
    }
    let mut open = [false; 6];
    if rng.chance(cfg.p_open) {
        for o in open.iter_mut() {
            *o = rng.chance(0.4);
        }
        if !open.iter().any(|&b| b) {
            open[rng.below(6)] = true;
        }
    }
    (label, solid_id, open)
}

pub fn generate(seed: u64, cfg: &GenConfig) -> Generated {
    let mut rng = Rng::new(seed);
    let dims = cfg.dims;
    let [nx, ny, nz] = dims;
    let n = nx * ny * nz;
    let idx = |x: usize, y: usize, z: usize| x + nx * (y + ny * z);

    // --- labels (retry until there is a reasonable amount of fluid)
    let (mut label, mut solid_id, mut open) = make_labels(&mut rng, cfg);
    for _ in 0..8 {
        if label.iter().filter(|&&l| l == FLUID).count() * 50 >= n {
            break;
        }
        let r = make_labels(&mut rng, cfg);
        label = r.0;
        solid_id = r.1;
        open = r.2;
    }
    if label.iter().filter(|&&l| l == FLUID).count() * 50 < n {
        label = vec![FLUID; n];
        solid_id = vec![0; n];
    }

    // --- density
    let ratio = match cfg.force_ratio {
        Some(r) => r,
        None => {
            if rng.chance(0.15) {
                1.0
            } else {
                10f32.powf(rng.range(0.0, cfg.max_log10_ratio))
            }
        }
    };
    let tf = density_t(&mut rng, dims);
    let ln_r = ratio.max(1.0).ln();
    let mut rho = vec![1.0f32; n];
    for z in 0..nz {
        for y in 0..ny {
            for x in 0..nx {
                rho[idx(x, y, z)] =
                    (ln_r * tf([x as f32 + 0.5, y as f32 + 0.5, z as f32 + 0.5])).exp();
            }
        }
    }

    // --- face coefficients
    let mut case = Case::empty(dims);
    case.label = label;
    // beta for a face between optional cells (None = outside the domain on a side that is `open`)
    let face_beta = |lo: Option<usize>,
                     hi: Option<usize>,
                     open_side: bool,
                     label: &[u32],
                     rho: &[f32]|
     -> f32 {
        match (lo, hi) {
            (Some(a), Some(b)) => {
                let (la, lb) = (label[a], label[b]);
                if la == SOLID || lb == SOLID || (la != FLUID && lb != FLUID) {
                    0.0
                } else if la == FLUID && lb == FLUID {
                    1.0 / (0.5 * (rho[a] + rho[b]))
                } else if la == FLUID {
                    1.0 / rho[a]
                } else {
                    1.0 / rho[b]
                }
            }
            (Some(c), None) | (None, Some(c)) => {
                if open_side && label[c] == FLUID {
                    1.0 / rho[c]
                } else {
                    0.0
                }
            }
            (None, None) => 0.0,
        }
    };
    for z in 0..nz {
        for y in 0..ny {
            for x in 0..=nx {
                let lo = (x > 0).then(|| idx(x - 1, y, z));
                let hi = (x < nx).then(|| idx(x, y, z));
                let side = if x == 0 { 0 } else { 1 };
                case.bx[ui(dims, x, y, z)] = face_beta(lo, hi, open[side], &case.label, &rho);
            }
        }
    }
    for z in 0..nz {
        for y in 0..=ny {
            for x in 0..nx {
                let lo = (y > 0).then(|| idx(x, y - 1, z));
                let hi = (y < ny).then(|| idx(x, y, z));
                let side = if y == 0 { 2 } else { 3 };
                case.by[vi(dims, x, y, z)] = face_beta(lo, hi, open[side], &case.label, &rho);
            }
        }
    }
    for z in 0..=nz {
        for y in 0..ny {
            for x in 0..nx {
                let lo = (z > 0).then(|| idx(x, y, z - 1));
                let hi = (z < nz).then(|| idx(x, y, z));
                let side = if z == 0 { 4 } else { 5 };
                case.bz[wi(dims, x, y, z)] = face_beta(lo, hi, open[side], &case.label, &rho);
            }
        }
    }

    // --- velocity: modes (turbulent, multi-scale) + divergent blobs
    let nmodes = 8 + rng.below(16);
    let lam_min = rng.range(3.0, 8.0);
    let mx = Modes::new(&mut rng, nmodes, lam_min, nx as f32);
    let my = Modes::new(&mut rng, nmodes, lam_min, nx as f32);
    let mz = Modes::new(&mut rng, nmodes, lam_min, nx as f32);
    let nb = rng.below(4);
    let blobs: Vec<Blob> = (0..nb)
        .map(|_| Blob {
            c: [
                rng.f32() * nx as f32,
                rng.f32() * ny as f32,
                rng.f32() * nz as f32,
            ],
            sigma: rng.range(0.05, 0.25) * nx as f32,
            amp: [rng.normal(), rng.normal(), rng.normal()],
        })
        .collect();
    let blob_v = |p: [f32; 3], comp: usize| -> f32 {
        let mut s = 0.0;
        for b in &blobs {
            let d = [p[0] - b.c[0], p[1] - b.c[1], p[2] - b.c[2]];
            let r2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
            // radial source/sink plus a drift: genuinely divergent
            s += (d[comp] / b.sigma * 1.5 + b.amp[comp]) * (-r2 / (2.0 * b.sigma * b.sigma)).exp();
        }
        s
    };
    let mut solid_vel = vec![[0.0f32; 3]; 4];
    if cfg.obstacle_velocity {
        for sv in solid_vel.iter_mut().skip(1) {
            if rng.chance(0.5) {
                *sv = [rng.normal(), rng.normal(), rng.normal()];
            }
        }
    }
    let mut mac = Mac {
        u: vec![0.0; case.bx.len()],
        v: vec![0.0; case.by.len()],
        w: vec![0.0; case.bz.len()],
    };
    // adjacent solid velocity for a wall face
    let wall_vel = |a: Option<usize>, b: Option<usize>, comp: usize| -> f32 {
        for c in [a, b].into_iter().flatten() {
            if solid_id[c] != 0 {
                return solid_vel[solid_id[c] as usize][comp];
            }
        }
        0.0
    };
    for z in 0..nz {
        for y in 0..ny {
            for x in 0..=nx {
                let i = ui(dims, x, y, z);
                let lo = (x > 0).then(|| idx(x - 1, y, z));
                let hi = (x < nx).then(|| idx(x, y, z));
                let touches_fluid = [lo, hi].iter().flatten().any(|&c| case.label[c] == FLUID);
                mac.u[i] = if !touches_fluid {
                    0.0
                } else if case.bx[i] > 0.0 {
                    let p = [x as f32, y as f32 + 0.5, z as f32 + 0.5];
                    mx.eval(p) + blob_v(p, 0)
                } else {
                    wall_vel(lo, hi, 0)
                };
            }
        }
    }
    for z in 0..nz {
        for y in 0..=ny {
            for x in 0..nx {
                let i = vi(dims, x, y, z);
                let lo = (y > 0).then(|| idx(x, y - 1, z));
                let hi = (y < ny).then(|| idx(x, y, z));
                let touches_fluid = [lo, hi].iter().flatten().any(|&c| case.label[c] == FLUID);
                mac.v[i] = if !touches_fluid {
                    0.0
                } else if case.by[i] > 0.0 {
                    let p = [x as f32 + 0.5, y as f32, z as f32 + 0.5];
                    my.eval(p) + blob_v(p, 1)
                } else {
                    wall_vel(lo, hi, 1)
                };
            }
        }
    }
    for z in 0..=nz {
        for y in 0..ny {
            for x in 0..nx {
                let i = wi(dims, x, y, z);
                let lo = (z > 0).then(|| idx(x, y, z - 1));
                let hi = (z < nz).then(|| idx(x, y, z));
                let touches_fluid = [lo, hi].iter().flatten().any(|&c| case.label[c] == FLUID);
                mac.w[i] = if !touches_fluid {
                    0.0
                } else if case.bz[i] > 0.0 {
                    let p = [x as f32 + 0.5, y as f32 + 0.5, z as f32];
                    mz.eval(p) + blob_v(p, 2)
                } else {
                    wall_vel(lo, hi, 2)
                };
            }
        }
    }
    // D = flux sum
    for z in 0..nz {
        for y in 0..ny {
            for x in 0..nx {
                let i = idx(x, y, z);
                if case.label[i] != FLUID {
                    continue;
                }
                case.d[i] = mac.u[ui(dims, x + 1, y, z)] - mac.u[ui(dims, x, y, z)]
                    + mac.v[vi(dims, x, y + 1, z)]
                    - mac.v[vi(dims, x, y, z)]
                    + mac.w[wi(dims, x, y, z + 1)]
                    - mac.w[wi(dims, x, y, z)];
            }
        }
    }

    // --- compatibility on floating components, reference solution, warm start
    let op = Operator::new(&case, cfg.solve);
    let mut d = case.d.clone();
    op.null.project(&mut d);
    case.d = d;
    let (mut ref_iters, mut ref_res) = (0, 0.0);
    if cfg.solve {
        let r = op.cg(&case.d, None, 1e-6, 400, Precond::Multigrid);
        ref_iters = r.iters;
        ref_res = r.rel_res;
        case.q_ref = r.x;
    }
    if !rng.chance(cfg.p_zero_warm) {
        // previous-step-like solution: scaled reference (or a smooth guess) plus smooth noise
        let (src, rms): (Vec<f32>, f32) = if cfg.solve {
            let s = case.q_ref.clone();
            let rms = (s.iter().map(|v| v * v).sum::<f32>() / n as f32).sqrt();
            (s, rms)
        } else {
            (vec![0.0; n], 0.0)
        };
        let alpha = rng.range(cfg.warm_alpha.0, cfg.warm_alpha.1);
        let noise_amp = rms * rng.range(cfg.warm_noise.0, cfg.warm_noise.1);
        let m = Modes::new(&mut rng, 8, 3.0, nx as f32);
        for z in 0..nz {
            for y in 0..ny {
                for x in 0..nx {
                    let i = idx(x, y, z);
                    if case.label[i] == FLUID {
                        case.q_prev[i] =
                            alpha * src[i] + noise_amp * m.eval([x as f32, y as f32, z as f32]);
                    }
                }
            }
        }
    }
    Generated {
        case,
        mac,
        ref_iters,
        ref_res,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dump;

    #[test]
    fn deterministic() {
        let cfg = GenConfig::train([16, 16, 16]);
        let a = generate(5, &cfg);
        let b = generate(5, &cfg);
        assert_eq!(a.case.label, b.case.label);
        assert_eq!(a.case.bx, b.case.bx);
        assert_eq!(a.case.d, b.case.d);
        assert_eq!(a.case.q_ref, b.case.q_ref);
        let c = generate(6, &cfg);
        assert_ne!(a.case.d, c.case.d);
    }

    #[test]
    fn statistics_cover_the_design_space() {
        let cfg = GenConfig::train([32, 32, 32]);
        let (mut air, mut solid, mut open_cases, mut max_ratio, mut zero_warm) =
            (0, 0, 0, 1.0f32, 0);
        let mut bad = 0;
        let total = 60;
        for s in 0..total {
            let g = generate(1000 + s, &cfg);
            let c = &g.case;
            if c.label.iter().any(|&l| l == AIR) {
                air += 1;
            }
            if c.label.iter().any(|&l| l == SOLID) {
                solid += 1;
            }
            if c.q_prev.iter().all(|&v| v == 0.0) {
                zero_warm += 1;
            }
            // beta invariants: wall faces next to solids are exactly 0; fluid-solid never couples
            let [nx, ny, nz] = c.dims;
            let mut open_case = false;
            for z in 0..nz {
                for y in 0..ny {
                    for x in 0..=nx {
                        let b = c.bx[ui(c.dims, x, y, z)];
                        if x == 0 || x == nx {
                            open_case |= b > 0.0;
                        } else {
                            let (l, h) = (c.label[c.ci(x - 1, y, z)], c.label[c.ci(x, y, z)]);
                            if l == SOLID || h == SOLID {
                                assert_eq!(b, 0.0);
                            }
                        }
                    }
                }
            }
            if open_case {
                open_cases += 1;
            }
            let bmax =
                c.bx.iter()
                    .chain(&c.by)
                    .chain(&c.bz)
                    .cloned()
                    .fold(0.0, f32::max);
            let bmin =
                c.bx.iter()
                    .chain(&c.by)
                    .chain(&c.bz)
                    .cloned()
                    .filter(|&b| b > 0.0)
                    .fold(f32::MAX, f32::min);
            max_ratio = max_ratio.max(bmax / bmin);
            if g.ref_res > 1e-5 {
                eprintln!(
                    "unsolved seed {} iters {} res {:.2e}",
                    1000 + s,
                    g.ref_iters,
                    g.ref_res
                );
                bad += 1;
            }
            assert!(c.q_ref.iter().all(|v| v.is_finite()));
        }
        eprintln!("air {air} solid {solid} open {open_cases} zero_warm {zero_warm} max_beta_ratio {max_ratio} unsolved {bad}/{total}");
        assert!(air >= 10 && solid >= 15 && open_cases >= 3 && zero_warm >= 15 && zero_warm <= 50);
        assert!(max_ratio > 500.0, "max beta ratio {max_ratio}");
        assert!(
            bad == 0,
            "{bad} cases exceed 1e-5 true residual (f32 rounding of x)"
        );
    }

    #[test]
    fn dump_round_trip() {
        let g = generate(3, &GenConfig::train([16, 16, 16]));
        let mut buf = Vec::new();
        dump::write_case(&mut buf, &g.case).unwrap();
        let c = dump::read_case(&mut &buf[..]).unwrap();
        assert_eq!(c.dims, g.case.dims);
        assert_eq!(c.label, g.case.label);
        assert_eq!(c.bx, g.case.bx);
        assert_eq!(c.bz, g.case.bz);
        assert_eq!(c.d, g.case.d);
        assert_eq!(c.q_prev, g.case.q_prev);
        assert_eq!(c.q_ref, g.case.q_ref);
        assert_eq!(&buf[0..4], b"NFPC");
    }

    #[test]
    fn supports_16_and_64() {
        for dims in [[16, 16, 16], [64, 64, 64]] {
            let g = generate(1, &GenConfig::train(dims));
            assert!(g.ref_res < 1e-5, "{dims:?} res {}", g.ref_res);
        }
    }
}
