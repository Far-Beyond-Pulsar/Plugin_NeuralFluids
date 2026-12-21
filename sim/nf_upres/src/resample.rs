//! Grid resampling shared by data preparation, training, evaluation and the GPU parity test.
//! Layout everywhere: `[z][y][x]`, `i = x + nx*(y + ny*z)`, cell centres at integer coordinates.
use rayon::prelude::*;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Kind {
    Trilinear,
    CatmullRom,
}

pub fn n_of(d: [usize; 3]) -> usize {
    d[0] * d[1] * d[2]
}

/// Conservative box filter: every coarse cell is the mean of its `r^3` children (`d` = fine dims, divisible by `r`).
pub fn box_down(f: &[f32], d: [usize; 3], r: usize) -> Vec<f32> {
    let cd = [d[0] / r, d[1] / r, d[2] / r];
    let mut out = vec![0.0f32; n_of(cd)];
    let inv = 1.0 / (r * r * r) as f32;
    out.par_chunks_mut(cd[0] * cd[1]).enumerate().for_each(|(cz, o)| {
        for cy in 0..cd[1] {
            for cx in 0..cd[0] {
                let mut s = 0.0f32;
                for sz in 0..r {
                    for sy in 0..r {
                        let row = (cx * r) + d[0] * ((cy * r + sy) + d[1] * (cz * r + sz));
                        for sx in 0..r {
                            s += f[row + sx];
                        }
                    }
                }
                o[cx + cd[0] * cy] = s * inv;
            }
        }
    });
    out
}

/// Catmull-Rom weights for the 4 taps `i0-1..i0+2` at fraction `t`.
pub fn cr_weights(t: f32) -> [f32; 4] {
    let (t2, t3) = (t * t, t * t * t);
    [0.5 * (-t3 + 2.0 * t2 - t), 0.5 * (3.0 * t3 - 5.0 * t2 + 2.0), 0.5 * (-3.0 * t3 + 4.0 * t2 + t), 0.5 * (t3 - t2)]
}

/// For child `s` of `r`: (index offset of the first tap relative to the coarse cell, 4 tap weights; taps beyond 2 are 0 for trilinear).
/// Child centre in coarse units relative to the parent centre is `o = (s + 0.5)/r - 0.5`.
pub fn axis_taps(s: usize, r: usize, kind: Kind) -> (i32, [f32; 4]) {
    let o = (s as f32 + 0.5) / r as f32 - 0.5;
    let fl = o.floor();
    let t = o - fl; // [0,1)
    let i0 = fl as i32; // base cell relative to the parent
    match kind {
        Kind::Trilinear => (i0, [1.0 - t, t, 0.0, 0.0]),
        Kind::CatmullRom => (i0 - 1, cr_weights(t)),
    }
}

/// Separable interpolation of a coarse scalar field to `r x` its resolution (edge cells replicate).
pub fn upsample(c: &[f32], cd: [usize; 3], r: usize, kind: Kind) -> Vec<f32> {
    let taps: Vec<(i32, [f32; 4])> = (0..r).map(|s| axis_taps(s, r, kind)).collect();
    // pass x
    let fx = cd[0] * r;
    let mut a = vec![0.0f32; fx * cd[1] * cd[2]];
    a.par_chunks_mut(fx).enumerate().for_each(|(row, o)| {
        let src = &c[row * cd[0]..(row + 1) * cd[0]];
        for x in 0..fx {
            let (cx, s) = (x / r, x % r);
            let (b, w) = taps[s];
            let mut v = 0.0;
            for k in 0..4 {
                if w[k] != 0.0 {
                    let i = (cx as i32 + b + k as i32).clamp(0, cd[0] as i32 - 1) as usize;
                    v += w[k] * src[i];
                }
            }
            o[x] = v;
        }
    });
    // pass y
    let fy = cd[1] * r;
    let mut b2 = vec![0.0f32; fx * fy * cd[2]];
    b2.par_chunks_mut(fx * fy).enumerate().for_each(|(z, o)| {
        for y in 0..fy {
            let (cy, s) = (y / r, y % r);
            let (b, w) = taps[s];
            let dst = &mut o[y * fx..(y + 1) * fx];
            for k in 0..4 {
                if w[k] != 0.0 {
                    let i = (cy as i32 + b + k as i32).clamp(0, cd[1] as i32 - 1) as usize;
                    let src = &a[(i + cd[1] * z) * fx..(i + cd[1] * z + 1) * fx];
                    for (d, s) in dst.iter_mut().zip(src) {
                        *d += w[k] * s;
                    }
                }
            }
        }
    });
    // pass z
    let fz = cd[2] * r;
    let mut out = vec![0.0f32; fx * fy * fz];
    out.par_chunks_mut(fx * fy).enumerate().for_each(|(z, o)| {
        let (cz, s) = (z / r, z % r);
        let (b, w) = taps[s];
        for k in 0..4 {
            if w[k] != 0.0 {
                let i = (cz as i32 + b + k as i32).clamp(0, cd[2] as i32 - 1) as usize;
                let src = &b2[i * fx * fy..(i + 1) * fx * fy];
                for (d, s) in o.iter_mut().zip(src) {
                    *d += w[k] * s;
                }
            }
        }
    });
    out
}

/// Add to the children of each coarse cell the constant that makes their mean equal the coarse value.
pub fn shift_to_mean(f: &mut [f32], c: &[f32], cd: [usize; 3], r: usize) {
    let fd = [cd[0] * r, cd[1] * r, cd[2] * r];
    let inv = 1.0 / (r * r * r) as f32;
    let (fx, fy) = (fd[0], fd[1]);
    // process per coarse z slab
    f.par_chunks_mut(fx * fy * r).enumerate().for_each(|(cz, slab)| {
        for cy in 0..cd[1] {
            for cx in 0..cd[0] {
                let mut s = 0.0f32;
                for sz in 0..r {
                    for sy in 0..r {
                        let row = cx * r + fx * (cy * r + sy + fy * sz);
                        for sx in 0..r {
                            s += slab[row + sx];
                        }
                    }
                }
                let delta = c[cx + cd[0] * (cy + cd[1] * cz)] - s * inv;
                for sz in 0..r {
                    for sy in 0..r {
                        let row = cx * r + fx * (cy * r + sy + fy * sz);
                        for sx in 0..r {
                            slab[row + sx] += delta;
                        }
                    }
                }
            }
        }
    });
}

/// The analytic correction after any estimate `f` of the fine field: non-negative, zero in solid fine cells (when a mask is
/// given), and the mean of each coarse cell's children exactly the coarse value (multiplicative, so zeros stay zero;
/// if every child was clamped to zero but the coarse value is positive, the mass is spread evenly over the non-solid children).
pub fn conserve(f: &mut [f32], c: &[f32], cd: [usize; 3], r: usize, solid: Option<&[u8]>) {
    let fd = [cd[0] * r, cd[1] * r, cd[2] * r];
    let (fx, fy) = (fd[0], fd[1]);
    let r3 = (r * r * r) as f32;
    f.par_chunks_mut(fx * fy * r).enumerate().for_each(|(cz, slab)| {
        for cy in 0..cd[1] {
            for cx in 0..cd[0] {
                let cv = c[cx + cd[0] * (cy + cd[1] * cz)];
                let mut s = 0.0f32;
                let mut free = 0u32;
                for sz in 0..r {
                    for sy in 0..r {
                        let row = cx * r + fx * (cy * r + sy + fy * sz);
                        for sx in 0..r {
                            let blocked = solid.map_or(false, |m| m[row + sx + fx * fy * cz * r] != 0);
                            if blocked {
                                slab[row + sx] = 0.0;
                            } else {
                                free += 1;
                                let v = slab[row + sx].max(0.0);
                                slab[row + sx] = v;
                                s += v;
                            }
                        }
                    }
                }
                let target = cv.max(0.0) * r3;
                if s > 1e-30 {
                    let k = target / s;
                    for sz in 0..r {
                        for sy in 0..r {
                            let row = cx * r + fx * (cy * r + sy + fy * sz);
                            for sx in 0..r {
                                slab[row + sx] *= k;
                            }
                        }
                    }
                } else if free > 0 && target > 0.0 {
                    let v = target / free as f32;
                    for sz in 0..r {
                        for sy in 0..r {
                            let row = cx * r + fx * (cy * r + sy + fy * sz);
                            for sx in 0..r {
                                let blocked = solid.map_or(false, |m| m[row + sx + fx * fy * cz * r] != 0);
                                if !blocked {
                                    slab[row + sx] = v;
                                }
                            }
                        }
                    }
                }
            }
        }
    });
}

/// Baseline used by the network and the comparisons: interpolate, then shift to the exact coarse means.
pub fn baseline_shifted(c: &[f32], cd: [usize; 3], r: usize, kind: Kind) -> Vec<f32> {
    let mut b = upsample(c, cd, r, kind);
    shift_to_mean(&mut b, c, cd, r);
    b
}

/// Max over coarse cells of |mean(children) - coarse|, and the relative error of the total mass.
pub fn conservation_error(f: &[f32], c: &[f32], cd: [usize; 3], r: usize) -> (f32, f64) {
    let b = box_down(f, [cd[0] * r, cd[1] * r, cd[2] * r], r);
    let mut mx = 0.0f32;
    let (mut sa, mut sb) = (0.0f64, 0.0f64);
    for (x, y) in b.iter().zip(c) {
        mx = mx.max((x - y).abs());
        sa += *x as f64;
        sb += *y as f64;
    }
    (mx, if sb > 0.0 { (sa - sb).abs() / sb } else { 0.0 })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn constant_field_is_reproduced() {
        let cd = [6, 5, 7];
        let c = vec![0.37f32; n_of(cd)];
        for r in [2, 4] {
            for k in [Kind::Trilinear, Kind::CatmullRom] {
                let f = upsample(&c, cd, r, k);
                assert!(f.iter().all(|v| (v - 0.37).abs() < 1e-6), "{k:?} r={r}");
            }
        }
    }
    #[test]
    fn linear_ramp_is_reproduced_by_both() {
        // a coarse ramp c(x) = x reproduces fine value (x + o) inside the domain
        let cd = [8, 4, 4];
        let c: Vec<f32> = (0..n_of(cd)).map(|i| (i % 8) as f32).collect();
        for k in [Kind::Trilinear, Kind::CatmullRom] {
            let f = upsample(&c, cd, 2, k);
            let fx = 16;
            for x in 3..13 {
                let want = (x / 2) as f32 + ((x % 2) as f32 + 0.5) / 2.0 - 0.5;
                assert!((f[x + fx * 3] - want).abs() < 1e-5, "{k:?} x={x} {} {}", f[x + fx * 3], want);
            }
        }
    }
    #[test]
    fn conserve_is_exact_nonnegative_and_masked() {
        let cd = [5, 4, 3];
        let r = 4;
        let mut rng = nf_neural::rng::Rng::new(3);
        let c: Vec<f32> = (0..n_of(cd)).map(|_| if rng.chance(0.3) { 0.0 } else { rng.f32() }).collect();
        let fd = [20, 16, 12];
        let mut f: Vec<f32> = (0..n_of(fd)).map(|_| rng.range(-0.5, 1.0)).collect();
        let solid: Vec<u8> = (0..n_of(fd)).map(|i| (i % 7 == 0) as u8).collect();
        conserve(&mut f, &c, cd, r, Some(&solid));
        assert!(f.iter().all(|&v| v >= 0.0));
        assert!(f.iter().zip(&solid).all(|(&v, &s)| s == 0 || v == 0.0));
        let (mx, tot) = conservation_error(&f, &c, cd, r);
        assert!(mx < 2e-6 && tot < 1e-6, "{mx} {tot}");
    }
    #[test]
    fn box_down_of_upsampled_shifted_is_identity() {
        let cd = [6, 6, 6];
        let mut rng = nf_neural::rng::Rng::new(5);
        let c: Vec<f32> = (0..n_of(cd)).map(|_| rng.f32()).collect();
        let f = baseline_shifted(&c, cd, 2, Kind::CatmullRom);
        let (mx, _) = conservation_error(&f, &c, cd, 2);
        assert!(mx < 1e-6);
    }
}
