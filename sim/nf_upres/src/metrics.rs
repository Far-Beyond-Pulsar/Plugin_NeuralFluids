//! Error metrics between a fine field estimate and the true fine field (both `n^3`, values ~[0,1]).
use rayon::prelude::*;

#[derive(Clone, Debug, Default)]
pub struct Errors {
    pub l1: f64,
    pub rmse: f64,
    pub psnr: f64,
    /// mean |grad p - grad t| over all voxels (forward differences, summed over the 3 axes)
    pub grad_l1: f64,
    /// L1 over voxels where either field exceeds 1e-3 (the part of the volume that holds smoke)
    pub l1_occ: f64,
    pub occ_frac: f64,
}

pub fn errors(p: &[f32], t: &[f32], n: usize) -> Errors {
    let (mut s1, mut s2, mut so, mut no) = (0.0f64, 0.0f64, 0.0f64, 0usize);
    for (a, b) in p.iter().zip(t) {
        let d = (a - b).abs() as f64;
        s1 += d;
        s2 += d * d;
        if *a > 1e-3 || *b > 1e-3 {
            so += d;
            no += 1;
        }
    }
    let tot = p.len() as f64;
    let mut g = 0.0f64;
    let strides = [1usize, n, n * n];
    for (ax, &st) in strides.iter().enumerate() {
        g += (0..n * n * n)
            .into_par_iter()
            .map(|i| {
                let c = [i % n, (i / n) % n, i / (n * n)][ax];
                if c + 1 >= n {
                    0.0
                } else {
                    (((p[i + st] - p[i]) - (t[i + st] - t[i])).abs()) as f64
                }
            })
            .sum::<f64>();
    }
    let mse = s2 / tot;
    Errors { l1: s1 / tot, rmse: mse.sqrt(), psnr: if mse > 0.0 { 10.0 * (1.0 / mse).log10() } else { 99.0 }, grad_l1: g / tot, l1_occ: if no > 0 { so / no as f64 } else { 0.0 }, occ_frac: no as f64 / tot }
}

// ------------------------------------------------------------------ FFT

fn fft1(re: &mut [f64], im: &mut [f64]) {
    let n = re.len();
    let mut j = 0;
    for i in 1..n {
        let mut bit = n >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }
    let mut len = 2;
    while len <= n {
        let ang = -2.0 * std::f64::consts::PI / len as f64;
        let (wr, wi) = (ang.cos(), ang.sin());
        for s in (0..n).step_by(len) {
            let (mut cr, mut ci) = (1.0f64, 0.0f64);
            for k in 0..len / 2 {
                let (a, b) = (s + k, s + k + len / 2);
                let (tr, ti) = (re[b] * cr - im[b] * ci, re[b] * ci + im[b] * cr);
                re[b] = re[a] - tr;
                im[b] = im[a] - ti;
                re[a] += tr;
                im[a] += ti;
                let nr = cr * wr - ci * wi;
                ci = cr * wi + ci * wr;
                cr = nr;
            }
        }
        len <<= 1;
    }
}

/// Radial power spectrum (shell sums of |F|^2 / N^6 over integer shells `round(|k|)`), index = shell, length `n/2 + 1`.
pub fn power_spectrum(f: &[f32], n: usize) -> Vec<f64> {
    let mut re: Vec<f64> = f.iter().map(|&v| v as f64).collect();
    let mut im = vec![0.0f64; re.len()];
    // x lines
    for axis in 0..3 {
        let stride = [1usize, n, n * n][axis];
        // gather lines in parallel, transform, scatter (serially safe via index sets)
        let lines: Vec<(Vec<f64>, Vec<f64>, usize)> = (0..n * n)
            .into_par_iter()
            .map(|l| {
                let (a, b) = (l % n, l / n);
                let base = match axis {
                    0 => n * (a + n * b),
                    1 => a + n * n * b,
                    _ => a + n * b,
                };
                let mut lr: Vec<f64> = (0..n).map(|k| re[base + k * stride]).collect();
                let mut li: Vec<f64> = (0..n).map(|k| im[base + k * stride]).collect();
                fft1(&mut lr, &mut li);
                (lr, li, base)
            })
            .collect();
        for (lr, li, base) in lines {
            for k in 0..n {
                re[base + k * stride] = lr[k];
                im[base + k * stride] = li[k];
            }
        }
    }
    let norm = (n * n * n) as f64;
    let mut e = vec![0.0f64; n / 2 + 2];
    for z in 0..n {
        let kz = if z > n / 2 { z as i64 - n as i64 } else { z as i64 };
        for y in 0..n {
            let ky = if y > n / 2 { y as i64 - n as i64 } else { y as i64 };
            for x in 0..n {
                let kx = if x > n / 2 { x as i64 - n as i64 } else { x as i64 };
                let k = ((kx * kx + ky * ky + kz * kz) as f64).sqrt().round() as usize;
                if k <= n / 2 {
                    let i = x + n * (y + n * z);
                    e[k] += (re[i] * re[i] + im[i] * im[i]) / (norm * norm);
                }
            }
        }
    }
    e.truncate(n / 2 + 1);
    e
}

/// How much of the "detail" (estimate minus baseline) agrees with the true detail (truth minus baseline).
#[derive(Clone, Debug, Default)]
pub struct Detail {
    /// cosine between the two detail fields
    pub corr: f64,
    /// |detail_est|^2 / |detail_true|^2
    pub energy_ratio: f64,
    /// |detail_est - detail_true|^2 / |detail_true|^2 (below 1: the detail helps; above 1: it hurts)
    pub resid_ratio: f64,
}

pub fn detail(est: &[f32], truth: &[f32], base: &[f32]) -> Detail {
    let (mut dd, mut ee, mut tt, mut rr) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
    for i in 0..est.len() {
        let e = (est[i] - base[i]) as f64;
        let t = (truth[i] - base[i]) as f64;
        dd += e * t;
        ee += e * e;
        tt += t * t;
        rr += (e - t) * (e - t);
    }
    Detail { corr: dd / (ee.sqrt() * tt.sqrt() + 1e-30), energy_ratio: ee / (tt + 1e-30), resid_ratio: rr / (tt + 1e-30) }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn spectrum_of_a_single_mode() {
        let n = 32;
        let f: Vec<f32> = (0..n * n * n).map(|i| (2.0 * std::f32::consts::PI * 5.0 * (i % n) as f32 / n as f32).cos()).collect();
        let e = power_spectrum(&f, n);
        let tot: f64 = e.iter().sum();
        assert!((e[5] / tot - 1.0).abs() < 1e-6, "{:?}", &e[..8]);
        // Parseval: sum |f|^2 / N^3 = sum E
        let ms: f64 = f.iter().map(|&v| (v as f64).powi(2)).sum::<f64>() / f.len() as f64;
        assert!((tot - ms).abs() < 1e-6 * ms.max(1.0), "{tot} {ms}");
    }
    #[test]
    fn errors_basic() {
        let n = 8;
        let a = vec![0.5f32; n * n * n];
        let b = vec![0.25f32; n * n * n];
        let e = errors(&a, &b, n);
        assert!((e.l1 - 0.25).abs() < 1e-9 && (e.rmse - 0.25).abs() < 1e-9 && e.grad_l1 == 0.0);
    }
}
