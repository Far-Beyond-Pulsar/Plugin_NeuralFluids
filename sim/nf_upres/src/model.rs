//! The upscaling network: a small fully convolutional net at COARSE resolution whose last layer emits `r^3` channels
//! (one per child cell, "pixel shuffle"), added to a Catmull-Rom baseline as a zero-mean-per-parent residual.
//!
//! Tensors are channel-major `[C][Z][Y][X]`. Convolutions are 3x3x3 with zero padding, LeakyReLU(0.01) on hidden layers.
//! Input channels: coarse density, coarse solid fraction, (optional) coarse cell-centred velocity / `VEL_SCALE`.
use crate::resample::*;
use nf_neural::net::kern;
use nf_neural::rng::Rng;
use rayon::prelude::*;

pub const SLOPE: f32 = kern_slope();
const fn kern_slope() -> f32 {
    0.01
}
pub const VEL_SCALE: f32 = 3.0;

#[derive(Clone, Debug, PartialEq)]
pub struct Config {
    pub r: usize,
    pub hidden: Vec<usize>,
    pub vel: bool,
}

impl Config {
    pub fn in_ch(&self) -> usize {
        2 + if self.vel { 3 } else { 0 }
    }
    /// (cin, cout) of each conv; the last one is the head with `r^3` outputs
    pub fn layers(&self) -> Vec<(usize, usize)> {
        let mut v = vec![];
        let mut c = self.in_ch();
        for &h in &self.hidden {
            v.push((c, h));
            c = h;
        }
        v.push((c, self.r * self.r * self.r));
        v
    }
    pub fn n_convs(&self) -> usize {
        self.hidden.len() + 1
    }
    pub fn params(&self) -> usize {
        self.layers().iter().map(|&(i, o)| o * i * 27 + o).sum()
    }
    /// multiply-accumulates per COARSE cell (convs only) and per output (fine) voxel
    pub fn macs_per_coarse(&self) -> usize {
        self.layers().iter().map(|&(i, o)| o * i * 27).sum()
    }
    pub fn macs_per_fine(&self) -> f64 {
        self.macs_per_coarse() as f64 / (self.r * self.r * self.r) as f64
    }
}

#[derive(Clone)]
pub struct Model {
    pub cfg: Config,
    pub theta: Vec<f32>,
}

impl Model {
    pub fn new(cfg: Config, seed: u64) -> Model {
        let mut rng = Rng::new(seed);
        let mut theta = Vec::with_capacity(cfg.params());
        let n = cfg.n_convs();
        for (li, (ci, co)) in cfg.layers().into_iter().enumerate() {
            let std = (2.0 / (27 * ci) as f32).sqrt();
            let head = li + 1 == n;
            for _ in 0..co * ci * 27 {
                theta.push(if head { 0.0 } else { rng.normal() * std });
            }
            theta.extend(std::iter::repeat(0.0).take(co));
        }
        Model { cfg, theta }
    }
    fn offsets(&self) -> Vec<(usize, usize)> {
        let mut o = vec![];
        let mut p = 0;
        for (ci, co) in self.cfg.layers() {
            o.push((p, p + co * ci * 27));
            p += co * ci * 27 + co;
        }
        o
    }
    pub fn layer_params(&self, li: usize) -> (&[f32], &[f32]) {
        let (wo, bo) = self.offsets()[li];
        let (_ci, co) = self.cfg.layers()[li];
        (&self.theta[wo..bo], &self.theta[bo..bo + co])
    }

    /// Activations of every layer (the last is the raw head, `[r^3][cells]`).
    pub fn forward_acts(&self, input: &[f32], cd: [usize; 3]) -> Vec<Vec<f32>> {
        let n = n_of(cd);
        let layers = self.cfg.layers();
        let offs = self.offsets();
        let mut acts: Vec<Vec<f32>> = Vec::with_capacity(layers.len());
        for (li, &(ci, co)) in layers.iter().enumerate() {
            let mut out = vec![0.0f32; co * n];
            let x: &[f32] = if li == 0 { input } else { &acts[li - 1] };
            let (wo, bo) = offs[li];
            kern::conv3_fwd(x, ci, &mut out, co, cd, &self.theta[wo..bo], &self.theta[bo..bo + co], li + 1 != layers.len());
            acts.push(out);
        }
        acts
    }

    /// Backprop from the gradient w.r.t. the raw head output; accumulates into `grad` (same layout as `theta`).
    pub fn backward(&self, input: &[f32], acts: &[Vec<f32>], mut g: Vec<f32>, cd: [usize; 3], grad: &mut [f32]) {
        let n = n_of(cd);
        let layers = self.cfg.layers();
        let offs = self.offsets();
        for li in (0..layers.len()).rev() {
            let (ci, co) = layers[li];
            let (wo, bo) = offs[li];
            let x: &[f32] = if li == 0 { input } else { &acts[li - 1] };
            let mut gin = if li > 0 { Some(vec![0.0f32; ci * n]) } else { None };
            let (gw, gb) = grad[wo..bo + co].split_at_mut(bo - wo);
            kern::conv3_bwd(Some(x), gin.as_deref_mut(), &g, ci, co, cd, &self.theta[wo..bo], gw, gb);
            if let Some(mut gi) = gin {
                // activation derivative of layer li-1 (output of that layer is x)
                gi.par_iter_mut().zip(x.par_iter()).for_each(|(g, &a)| {
                    if a < 0.0 {
                        *g *= SLOPE;
                    }
                });
                g = gi;
            }
        }
    }

    // ------------------------------------------------------------------ full pipeline pieces

    /// Pixel shuffle of the head, with the per-parent mean removed, added to `base` (the shifted baseline).
    pub fn combine(head: &[f32], base: &[f32], cd: [usize; 3], r: usize) -> Vec<f32> {
        let fx = cd[0] * r;
        let fy = cd[1] * r;
        let n = n_of(cd);
        let r3 = r * r * r;
        let mut out = base.to_vec();
        out.par_chunks_mut(fx * fy * r).enumerate().for_each(|(cz, slab)| {
            for cy in 0..cd[1] {
                for cx in 0..cd[0] {
                    let ci = cx + cd[0] * (cy + cd[1] * cz);
                    let mut mean = 0.0f32;
                    for k in 0..r3 {
                        mean += head[k * n + ci];
                    }
                    mean /= r3 as f32;
                    for sz in 0..r {
                        for sy in 0..r {
                            for sx in 0..r {
                                let k = (sz * r + sy) * r + sx;
                                slab[cx * r + sx + fx * (cy * r + sy + fy * sz)] += head[k * n + ci] - mean;
                            }
                        }
                    }
                }
            }
        });
        out
    }

    /// Adjoint of `combine` w.r.t. the head: `gfine` (fine layout) -> head-shaped gradient (mean removed).
    pub fn combine_adjoint(gfine: &[f32], cd: [usize; 3], r: usize) -> Vec<f32> {
        let fx = cd[0] * r;
        let fy = cd[1] * r;
        let n = n_of(cd);
        let r3 = r * r * r;
        let mut gh = vec![0.0f32; r3 * n];
        // parallel over k-channel would be strided; do per coarse z slab by splitting the output per k
        gh.par_chunks_mut(n).enumerate().for_each(|(k, gk)| {
            let (sz, sy, sx) = (k / (r * r), (k / r) % r, k % r);
            for cz in 0..cd[2] {
                for cy in 0..cd[1] {
                    for cx in 0..cd[0] {
                        gk[cx + cd[0] * (cy + cd[1] * cz)] = gfine[cx * r + sx + fx * (cy * r + sy + fy * (cz * r + sz))];
                    }
                }
            }
        });
        // remove the mean over k
        for ci in 0..n {
            let mut m = 0.0f32;
            for k in 0..r3 {
                m += gh[k * n + ci];
            }
            m /= r3 as f32;
            for k in 0..r3 {
                gh[k * n + ci] -= m;
            }
        }
        gh
    }

    /// Input tensor from coarse density, coarse solid fraction and optional coarse velocity (`[3][n]`).
    pub fn make_input(&self, c: &[f32], solid: &[f32], vel: Option<&[f32]>) -> Vec<f32> {
        let mut v = Vec::with_capacity(self.cfg.in_ch() * c.len());
        v.extend_from_slice(c);
        v.extend_from_slice(solid);
        if self.cfg.vel {
            let vel = vel.expect("model needs velocity");
            v.extend(vel.iter().map(|x| x / VEL_SCALE));
        }
        v
    }

    /// The complete reference upscale: network + shifted baseline + analytic conservation. `solid_fine` optional (1 = solid).
    pub fn upscale(&self, c: &[f32], cd: [usize; 3], solid_coarse: &[f32], vel: Option<&[f32]>, solid_fine: Option<&[u8]>) -> Vec<f32> {
        let r = self.cfg.r;
        let input = self.make_input(c, solid_coarse, vel);
        let acts = self.forward_acts(&input, cd);
        let base = baseline_shifted(c, cd, r, Kind::CatmullRom);
        let mut f = Self::combine(acts.last().unwrap(), &base, cd, r);
        conserve(&mut f, c, cd, r, solid_fine);
        f
    }

    // ------------------------------------------------------------------ file format NUP1

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut b = b"NUP1".to_vec();
        let put = |b: &mut Vec<u8>, v: u32| b.extend_from_slice(&v.to_le_bytes());
        put(&mut b, self.cfg.r as u32);
        put(&mut b, self.cfg.vel as u32);
        put(&mut b, self.cfg.hidden.len() as u32);
        for &h in &self.cfg.hidden {
            put(&mut b, h as u32);
        }
        for v in &self.theta {
            b.extend_from_slice(&v.to_le_bytes());
        }
        b
    }
    pub fn from_bytes(b: &[u8]) -> Result<Model, String> {
        if b.len() < 16 || &b[..4] != b"NUP1" {
            return Err("not an NUP1 file".into());
        }
        let rd = |o: usize| u32::from_le_bytes(b[o..o + 4].try_into().unwrap()) as usize;
        let (r, vel, nh) = (rd(4), rd(8) != 0, rd(12));
        let hidden: Vec<usize> = (0..nh).map(|i| rd(16 + 4 * i)).collect();
        let cfg = Config { r, hidden, vel };
        let start = 16 + 4 * nh;
        let n = cfg.params();
        if b.len() != start + 4 * n {
            return Err(format!("size {} != {}", b.len(), start + 4 * n));
        }
        let theta = (0..n).map(|i| f32::from_le_bytes(b[start + 4 * i..start + 4 * i + 4].try_into().unwrap())).collect();
        Ok(Model { cfg, theta })
    }
    pub fn save(&self, p: &std::path::Path) -> std::io::Result<()> {
        if let Some(d) = p.parent() {
            std::fs::create_dir_all(d)?;
        }
        std::fs::write(p, self.to_bytes())
    }
    pub fn load(p: &std::path::Path) -> Result<Model, String> {
        Model::from_bytes(&std::fs::read(p).map_err(|e| e.to_string())?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Finite-difference check of the whole chain: net backward + combine adjoint, through a smooth loss.
    #[test]
    fn gradient_check() {
        let cfg = Config { r: 2, hidden: vec![3, 3], vel: false };
        let mut m = Model::new(cfg.clone(), 1);
        let mut rng = Rng::new(9);
        for v in m.theta.iter_mut() {
            *v += rng.normal() * 0.05; // make the head non-zero too
        }
        let cd = [5, 4, 4];
        let n = n_of(cd);
        let input: Vec<f32> = (0..2 * n).map(|_| rng.f32()).collect();
        let c = &input[..n];
        let base = baseline_shifted(c, cd, 2, Kind::CatmullRom);
        let target: Vec<f32> = (0..n_of([10, 8, 8])).map(|_| rng.f32()).collect();
        let loss = |m: &Model| -> f64 {
            let acts = m.forward_acts(&input, cd);
            let f = Model::combine(acts.last().unwrap(), &base, cd, 2);
            f.iter().zip(&target).map(|(a, b)| 0.5 * ((a - b) as f64).powi(2)).sum()
        };
        let acts = m.forward_acts(&input, cd);
        let f = Model::combine(acts.last().unwrap(), &base, cd, 2);
        let gf: Vec<f32> = f.iter().zip(&target).map(|(a, b)| a - b).collect();
        let gh = Model::combine_adjoint(&gf, cd, 2);
        let mut grad = vec![0.0f32; m.theta.len()];
        m.backward(&input, &acts, gh, cd, &mut grad);
        let nl = m.cfg.layers().len();
        let offs = m.offsets();
        for (li, (_, co)) in m.cfg.layers().into_iter().enumerate() {
            if li + 1 != nl {
                for b in &mut m.theta[offs[li].1..offs[li].1 + co] {
                    *b = 0.5 + rng.f32(); // keep most units on the linear branch (kinks make finite differences meaningless)
                }
            }
        }
        let acts = m.forward_acts(&input, cd);
        let f = Model::combine(acts.last().unwrap(), &base, cd, 2);
        let gf: Vec<f32> = f.iter().zip(&target).map(|(a, b)| a - b).collect();
        let gh = Model::combine_adjoint(&gf, cd, 2);
        let mut grad = vec![0.0f32; m.theta.len()];
        m.backward(&input, &acts, gh, cd, &mut grad);
        let gmax = grad.iter().fold(0.0f32, |a, &b| a.max(b.abs())) as f64;
        let mut rels = vec![];
        for i in (0..m.theta.len()).step_by(3) {
            let h = 2e-3f32;
            let mut mp = m.clone();
            mp.theta[i] += h;
            let mut mm = m.clone();
            mm.theta[i] -= h;
            let fd = (loss(&mp) - loss(&mm)) / (2.0 * h as f64);
            let an = grad[i] as f64;
            rels.push((fd - an).abs() / fd.abs().max(an.abs()).max(1e-2 * gmax));
        }
        rels.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let med = rels[rels.len() / 2];
        let p90 = rels[rels.len() * 9 / 10];
        assert!(med < 5e-3 && p90 < 5e-2, "median {med} p90 {p90}");
    }

    #[test]
    fn zero_head_is_the_baseline_and_conserves() {
        let cfg = Config { r: 4, hidden: vec![4], vel: false };
        let m = Model::new(cfg, 2);
        let cd = [6, 6, 6];
        let mut rng = Rng::new(4);
        let c: Vec<f32> = (0..n_of(cd)).map(|_| if rng.chance(0.5) { 0.0 } else { rng.f32() }).collect();
        let f = m.upscale(&c, cd, &vec![0.0; n_of(cd)], None, None);
        let (mx, tot) = conservation_error(&f, &c, cd, 4);
        assert!(mx < 2e-6 && tot < 1e-6);
        assert!(f.iter().all(|&v| v >= 0.0));
    }

    #[test]
    fn file_round_trip() {
        let m = Model::new(Config { r: 2, hidden: vec![8, 8], vel: true }, 3);
        let m2 = Model::from_bytes(&m.to_bytes()).unwrap();
        assert_eq!(m.cfg, m2.cfg);
        assert_eq!(m.theta, m2.theta);
    }
}
