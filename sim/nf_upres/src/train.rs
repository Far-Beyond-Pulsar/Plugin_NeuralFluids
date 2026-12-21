//! Sample extraction and the loss for training (CPU).
use crate::data::*;
use crate::model::*;
use crate::resample::*;
use nf_neural::rng::Rng;
use rayon::prelude::*;

pub struct Sample {
    pub cd: [usize; 3],
    pub input: Vec<f32>,
    pub base: Vec<f32>,
    pub target: Vec<f32>,
}

fn flip<T: Copy>(a: &mut [T], d: [usize; 3], axis: usize) {
    let mut out = a.to_vec();
    for z in 0..d[2] {
        for y in 0..d[1] {
            for x in 0..d[0] {
                let p = [x, y, z];
                let mut q = p;
                q[axis] = d[axis] - 1 - p[axis];
                out[x + d[0] * (y + d[1] * z)] = a[q[0] + d[0] * (q[1] + d[1] * q[2])];
            }
        }
    }
    a.copy_from_slice(&out);
}

fn crop<T: Copy + Default>(src: &[T], n: usize, o: [usize; 3], s: usize) -> Vec<T> {
    let mut v = vec![T::default(); s * s * s];
    for z in 0..s {
        for y in 0..s {
            let i = o[0] + n * (o[1] + y + n * (o[2] + z));
            v[s * (y + s * z)..s * (y + s * z) + s].copy_from_slice(&src[i..i + s]);
        }
    }
    v
}

/// A random crop of `s` coarse cells per side (fine side `s*r`) from a frame; biased to occupied regions.
pub fn make_sample(scene: &SceneData, fr: &Frame, cfg: &Config, s: usize, rng: &mut Rng, augment: bool) -> Sample {
    let r = cfg.r;
    let n = scene.n;
    let fs = s * r;
    let mut o = [0usize; 3];
    let mut found = false;
    if !rng.chance(0.1) {
        for _ in 0..40 {
            let p = [rng.below(n), rng.below(n), rng.below(n)];
            if fr.dens[p[0] + n * (p[1] + n * p[2])] > 1300 {
                for a in 0..3 {
                    o[a] = (p[a] as i64 - (fs / 2) as i64).clamp(0, (n - fs) as i64) as usize;
                }
                found = true;
                break;
            }
        }
    }
    if !found {
        for a in 0..3 {
            o[a] = rng.below(n - fs + 1);
        }
    }
    for a in 0..3 {
        o[a] = o[a] / 4 * 4;
    }
    let mut fine = dequant_dens(&crop(&fr.dens, n, o, fs));
    let mut solid = crop(&scene.solid, n, o, fs);
    let vn = scene.vn;
    let vs = fs / 2;
    let vo = [o[0] / 2, o[1] / 2, o[2] / 2];
    let mut vel: Vec<Vec<f32>> = (0..3).map(|a| dequant_vel(&crop(&fr.vel[a * vn * vn * vn..(a + 1) * vn * vn * vn], vn, vo, vs))).collect();
    if augment {
        for ax in [0usize, 2] {
            if rng.chance(0.5) {
                flip(&mut fine, [fs; 3], ax);
                flip(&mut solid, [fs; 3], ax);
                for a in 0..3 {
                    flip(&mut vel[a], [vs; 3], ax);
                }
                vel[ax].iter_mut().for_each(|v| *v = -*v);
            }
        }
    }
    let cd = [s; 3];
    let c = box_down(&fine, [fs; 3], r);
    let sf: Vec<f32> = solid.iter().map(|&v| v as f32).collect();
    let sc = box_down(&sf, [fs; 3], r);
    let mut input = c.clone();
    input.extend_from_slice(&sc);
    if cfg.vel {
        for a in 0..3 {
            let cv = if r == 2 { vel[a].clone() } else { box_down(&vel[a], [vs; 3], r / 2) };
            input.extend(cv.iter().map(|x| x / VEL_SCALE));
        }
    }
    let base = baseline_shifted(&c, cd, r, Kind::CatmullRom);
    Sample { cd, input, base, target: fine }
}

/// Loss (L1 + lambda * gradient L1 on interior fine voxels) and, if `grad` is given, its gradient.
pub fn loss_and_grad(model: &Model, sm: &Sample, lambda: f32, bal: f32, grad: Option<&mut [f32]>) -> f64 {
    let r = model.cfg.r;
    let cd = sm.cd;
    let acts = model.forward_acts(&sm.input, cd);
    let pre = Model::combine(acts.last().unwrap(), &sm.base, cd, r);
    let fd = [cd[0] * r, cd[1] * r, cd[2] * r];
    let m = model.cfg.n_convs() * r;
    let (lo, hi) = (m, fd[0] - m);
    let nint = ((hi - lo) as f64).powi(3);
    let idx = |x: usize, y: usize, z: usize| x + fd[0] * (y + fd[1] * z);
    let mut d = vec![0.0f32; pre.len()];
    for z in lo..hi {
        for y in lo..hi {
            for x in lo..hi {
                let i = idx(x, y, z);
                d[i] = pre[i].max(0.0) - sm.target[i];
            }
        }
    }
    let mut loss = 0.0f64;
    let mut gd = vec![0.0f32; pre.len()];
    // balance: down-weight crops where even the baseline is far off (sharp stripes, turbulent mixing) so quiet smoke counts too
    let wgt = if bal > 0.0 {
        let mut b = 0.0f64;
        for z in lo..hi { for y in lo..hi { for x in lo..hi { let i = idx(x, y, z); b += (sm.base[i].max(0.0) - sm.target[i]).abs() as f64; } } }
        (bal as f64 / (b / nint + bal as f64)) as f32
    } else { 1.0 };
    let inv = wgt / nint as f32;
    for z in lo..hi {
        for y in lo..hi {
            for x in lo..hi {
                let i = idx(x, y, z);
                loss += d[i].abs() as f64;
                gd[i] += inv * d[i].signum();
            }
        }
    }
    loss *= wgt as f64 / nint;
    if lambda > 0.0 {
        let mut gl = 0.0f64;
        for z in lo..hi {
            for y in lo..hi {
                for x in lo..hi {
                    let i = idx(x, y, z);
                    for (ax, st) in [(x, 1usize), (y, fd[0]), (z, fd[0] * fd[1])] {
                        if ax + 1 < hi {
                            let e = d[i + st] - d[i];
                            gl += e.abs() as f64;
                            let g = lambda * inv * e.signum();
                            gd[i + st] += g;
                            gd[i] -= g;
                        }
                    }
                }
            }
        }
        loss += wgt as f64 * lambda as f64 * gl / nint;
    }
    if let Some(grad) = grad {
        for i in 0..gd.len() {
            if pre[i] <= 0.0 {
                gd[i] = 0.0;
            }
        }
        let gh = Model::combine_adjoint(&gd, cd, r);
        model.backward(&sm.input, &acts, gh, cd, grad);
    }
    loss
}

pub fn batch_grad(model: &Model, samples: &[Sample], lambda: f32, bal: f32) -> (f64, Vec<f32>) {
    let np = model.theta.len();
    let (l, g) = samples
        .par_iter()
        .map(|s| {
            let mut g = vec![0.0f32; np];
            let l = loss_and_grad(model, s, lambda, bal, Some(&mut g));
            (l, g)
        })
        .reduce(
            || (0.0, vec![0.0f32; np]),
            |mut a, b| {
                a.0 += b.0;
                a.1.iter_mut().zip(&b.1).for_each(|(x, y)| *x += y);
                a
            },
        );
    let k = 1.0 / samples.len() as f32;
    (l / samples.len() as f64, g.into_iter().map(|v| v * k).collect())
}

/// Round 2: a crop of a (real coarse frame, nudged fine frame) pair. Coarse density and velocity are the REAL coarse
/// simulation's; the solid fraction is the box filter of the fine solid mask (what the GPU prep pass computes).
pub fn make_pair_sample(pd: &PairData, fr: &PairFrame, cfg: &Config, s: usize, rng: &mut Rng, augment: bool) -> Sample {
    let r = pd.r;
    let (nc, n) = (pd.nc, pd.n);
    assert_eq!(cfg.r, r);
    let mut oc = [0usize; 3];
    let mut found = false;
    if !rng.chance(0.1) {
        for _ in 0..40 {
            let p = [rng.below(nc), rng.below(nc), rng.below(nc)];
            if fr.c_dens[p[0] + nc * (p[1] + nc * p[2])] > 1300 {
                for a in 0..3 {
                    oc[a] = (p[a] as i64 - (s / 2) as i64).clamp(0, (nc - s) as i64) as usize;
                }
                found = true;
                break;
            }
        }
    }
    if !found {
        for a in 0..3 {
            oc[a] = rng.below(nc - s + 1);
        }
    }
    let of = [oc[0] * r, oc[1] * r, oc[2] * r];
    let fs = s * r;
    let mut c = dequant_dens(&crop(&fr.c_dens, nc, oc, s));
    let mut vel: Vec<Vec<f32>> = (0..3).map(|a| dequant_vel(&crop(&fr.c_vel[a * nc * nc * nc..(a + 1) * nc * nc * nc], nc, oc, s))).collect();
    let mut fine = dequant_dens(&crop(&fr.hi, n, of, fs));
    let mut solid = crop(&pd.solid, n, of, fs);
    if augment {
        for ax in [0usize, 2] {
            if rng.chance(0.5) {
                flip(&mut c, [s; 3], ax);
                flip(&mut fine, [fs; 3], ax);
                flip(&mut solid, [fs; 3], ax);
                for a in 0..3 {
                    flip(&mut vel[a], [s; 3], ax);
                }
                vel[ax].iter_mut().for_each(|v| *v = -*v);
            }
        }
    }
    let cd = [s; 3];
    let sf: Vec<f32> = solid.iter().map(|&v| v as f32).collect();
    let sc = box_down(&sf, [fs; 3], r);
    let mut input = c.clone();
    input.extend_from_slice(&sc);
    if cfg.vel {
        for a in 0..3 {
            input.extend(vel[a].iter().map(|x| x / VEL_SCALE));
        }
    }
    let base = baseline_shifted(&c, cd, r, Kind::CatmullRom);
    Sample { cd, input, base, target: fine }
}
