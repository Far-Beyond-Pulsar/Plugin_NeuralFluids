//! Training-data files (`.nfd`): one file per simulated scene at N^3 (N = 128).
//!
//! magic `NFD1`, u32 N, u32 VN (velocity grid, N/2), u32 nframes, u32 family, u32 seed, then
//! `solid[N^3] u8`, then per frame: `f32 time`, `dens[N^3] u16` (value/65535, species fraction 0..1),
//! `vel[3][VN^3] i16` (cell-centred, box-filtered to VN, value/32767 * VEL_MAX m/s).
use crate::resample::*;
use rayon::prelude::*;
use std::io::{Read, Write};
use std::path::Path;

pub const VEL_MAX: f32 = 8.0;

pub struct Frame {
    pub time: f32,
    pub dens: Vec<u16>,
    pub vel: Vec<i16>,
}

pub struct SceneData {
    pub n: usize,
    pub vn: usize,
    pub family: u32,
    pub seed: u32,
    pub solid: Vec<u8>,
    pub frames: Vec<Frame>,
}

pub fn quant_dens(f: &[f32]) -> Vec<u16> {
    f.par_iter().map(|&v| (v.clamp(0.0, 1.0) * 65535.0 + 0.5) as u16).collect()
}
pub fn dequant_dens(q: &[u16]) -> Vec<f32> {
    q.par_iter().map(|&v| v as f32 / 65535.0).collect()
}
pub fn quant_vel(f: &[f32]) -> Vec<i16> {
    f.iter().map(|&v| ((v / VEL_MAX).clamp(-1.0, 1.0) * 32767.0).round() as i16).collect()
}
pub fn dequant_vel(q: &[i16]) -> Vec<f32> {
    q.iter().map(|&v| v as f32 / 32767.0 * VEL_MAX).collect()
}

impl SceneData {
    pub fn write(&self, p: &Path) -> std::io::Result<()> {
        let mut w = std::io::BufWriter::new(std::fs::File::create(p)?);
        w.write_all(b"NFD1")?;
        for v in [self.n, self.vn, self.frames.len(), self.family as usize, self.seed as usize] {
            w.write_all(&(v as u32).to_le_bytes())?;
        }
        w.write_all(&self.solid)?;
        for f in &self.frames {
            w.write_all(&f.time.to_le_bytes())?;
            w.write_all(bytemuck::cast_slice(&f.dens))?;
            w.write_all(bytemuck::cast_slice(&f.vel))?;
        }
        w.flush()
    }
    pub fn read(p: &Path) -> std::io::Result<SceneData> {
        let mut r = std::io::BufReader::with_capacity(1 << 22, std::fs::File::open(p)?);
        let mut h = [0u8; 24];
        r.read_exact(&mut h)?;
        assert_eq!(&h[..4], b"NFD1");
        let g = |i: usize| u32::from_le_bytes(h[4 + 4 * i..8 + 4 * i].try_into().unwrap()) as usize;
        let (n, vn, nf, family, seed) = (g(0), g(1), g(2), g(3) as u32, g(4) as u32);
        let mut solid = vec![0u8; n * n * n];
        r.read_exact(&mut solid)?;
        let mut frames = vec![];
        for _ in 0..nf {
            let mut t = [0u8; 4];
            r.read_exact(&mut t)?;
            let mut dens = vec![0u16; n * n * n];
            r.read_exact(bytemuck::cast_slice_mut(&mut dens))?;
            let mut vel = vec![0i16; 3 * vn * vn * vn];
            r.read_exact(bytemuck::cast_slice_mut(&mut vel))?;
            frames.push(Frame { time: f32::from_le_bytes(t), dens, vel });
        }
        Ok(SceneData { n, vn, family, seed, solid, frames })
    }
}

/// Cell-centred velocity from MAC faces, as three `n^3` arrays.
pub fn centre_velocity(u: &[f32], v: &[f32], w: &[f32], d: [usize; 3]) -> [Vec<f32>; 3] {
    let n = n_of(d);
    let mut o = [vec![0.0f32; n], vec![0.0f32; n], vec![0.0f32; n]];
    for z in 0..d[2] {
        for y in 0..d[1] {
            for x in 0..d[0] {
                let i = x + d[0] * (y + d[1] * z);
                o[0][i] = 0.5 * (u[x + (d[0] + 1) * (y + d[1] * z)] + u[x + 1 + (d[0] + 1) * (y + d[1] * z)]);
                o[1][i] = 0.5 * (v[x + d[0] * (y + (d[1] + 1) * z)] + v[x + d[0] * (y + 1 + (d[1] + 1) * z)]);
                o[2][i] = 0.5 * (w[i] + w[i + d[0] * d[1]]);
            }
        }
    }
    o
}

/// Family names (index = `family` in the file header).
pub const FAMILIES: [&str; 6] = ["smoke_plume", "hot_plume", "vortex_ring", "wind_pillars", "rayleigh_taylor", "gas_pour"];

/// The held-out rule: every fifth scene of each family (by `seed % 5 == 4`), whole scenes only.
pub fn is_validation(seed: u32) -> bool {
    seed % 5 == 4
}

pub fn list_scene_files(dir: &Path) -> Vec<std::path::PathBuf> {
    let mut v: Vec<_> = std::fs::read_dir(dir)
        .map(|r| r.filter_map(|e| e.ok()).map(|e| e.path()).filter(|p| p.extension().map_or(false, |x| x == "nfd")).collect())
        .unwrap_or_default();
    v.sort();
    v
}

/// Coarse-resolution views of a loaded frame (for evaluation): density `c`, solid fraction, velocity `[3][n]`.
pub struct CoarseView {
    pub cd: [usize; 3],
    pub c: Vec<f32>,
    pub solid: Vec<f32>,
    pub vel: Vec<f32>,
}

/// `fine` is the dequantised fine density; `vel` the stored `vn^3` velocity (dequantised, `[3][vn^3]`).
pub fn coarse_view(fine: &[f32], solid: &[u8], vel: &[f32], n: usize, vn: usize, r: usize) -> CoarseView {
    let cd = [n / r; 3];
    let c = box_down(fine, [n; 3], r);
    let sf: Vec<f32> = solid.iter().map(|&s| s as f32).collect();
    let solid = box_down(&sf, [n; 3], r);
    // velocity grid is n/2; to reach n/r: r=2 identity, r=4 box 2
    let nc = n_of(cd);
    let mut v = Vec::with_capacity(3 * nc);
    for a in 0..3 {
        let comp = &vel[a * vn * vn * vn..(a + 1) * vn * vn * vn];
        if r == 2 {
            v.extend_from_slice(comp);
        } else {
            v.extend(box_down(comp, [vn; 3], r / 2));
        }
    }
    CoarseView { cd, c, solid, vel: v }
}

// ---------------------------------------------------------------------------------------------------------------
// Round 2: pairs of (REAL coarse simulation frame, fine simulation nudged toward it), `.nfp`.
//
// magic `NFP1`, u32 r, u32 nc (coarse side), u32 n (fine side), u32 nframes, u32 family, u32 seed, u32 mode
// (0 = density + velocity nudged, 1 = velocity only), `solid[n^3] u8` (fine mask), then per frame `f32 time`,
// `c_dens[nc^3] u16`, `c_vel[3][nc^3] i16` (cell-centred), then `hi` = the nudged fine density, zero-run-length coded:
// u32 word count, then u16 words: a non-zero value is itself; `0, k` is a run of `k` zeros.

pub fn rle_encode(v: &[u16]) -> Vec<u16> {
    let mut out = Vec::new();
    let mut i = 0;
    while i < v.len() {
        if v[i] == 0 {
            let mut k = 1;
            while i + k < v.len() && v[i + k] == 0 && k < 65535 {
                k += 1;
            }
            out.push(0);
            out.push(k as u16);
            i += k;
        } else {
            out.push(v[i]);
            i += 1;
        }
    }
    out
}
pub fn rle_decode(w: &[u16], n: usize) -> Vec<u16> {
    let mut out = Vec::with_capacity(n);
    let mut i = 0;
    while i < w.len() {
        if w[i] == 0 {
            out.extend(std::iter::repeat(0u16).take(w[i + 1] as usize));
            i += 2;
        } else {
            out.push(w[i]);
            i += 1;
        }
    }
    assert_eq!(out.len(), n);
    out
}

pub struct PairFrame {
    pub time: f32,
    pub c_dens: Vec<u16>,
    pub c_vel: Vec<i16>,
    pub hi: Vec<u16>,
}

pub struct PairData {
    pub r: usize,
    pub nc: usize,
    pub n: usize,
    pub family: u32,
    pub seed: u32,
    pub mode: u32,
    pub solid: Vec<u8>,
    pub frames: Vec<PairFrame>,
}

impl PairData {
    pub fn write(&self, p: &Path) -> std::io::Result<()> {
        let mut w = std::io::BufWriter::new(std::fs::File::create(p)?);
        w.write_all(b"NFP1")?;
        for v in [self.r, self.nc, self.n, self.frames.len(), self.family as usize, self.seed as usize, self.mode as usize] {
            w.write_all(&(v as u32).to_le_bytes())?;
        }
        w.write_all(&self.solid)?;
        for f in &self.frames {
            w.write_all(&f.time.to_le_bytes())?;
            w.write_all(bytemuck::cast_slice(&f.c_dens))?;
            w.write_all(bytemuck::cast_slice(&f.c_vel))?;
            let enc = rle_encode(&f.hi);
            w.write_all(&(enc.len() as u32).to_le_bytes())?;
            w.write_all(bytemuck::cast_slice(&enc))?;
        }
        w.flush()
    }
    pub fn read(p: &Path) -> std::io::Result<PairData> {
        let mut r = std::io::BufReader::with_capacity(1 << 22, std::fs::File::open(p)?);
        let mut h = [0u8; 32];
        r.read_exact(&mut h)?;
        assert_eq!(&h[..4], b"NFP1");
        let g = |i: usize| u32::from_le_bytes(h[4 + 4 * i..8 + 4 * i].try_into().unwrap()) as usize;
        let (rr, nc, n, nf, family, seed, mode) = (g(0), g(1), g(2), g(3), g(4) as u32, g(5) as u32, g(6) as u32);
        let mut solid = vec![0u8; n * n * n];
        r.read_exact(&mut solid)?;
        let mut frames = vec![];
        for _ in 0..nf {
            let mut t = [0u8; 4];
            r.read_exact(&mut t)?;
            let mut c_dens = vec![0u16; nc * nc * nc];
            r.read_exact(bytemuck::cast_slice_mut(&mut c_dens))?;
            let mut c_vel = vec![0i16; 3 * nc * nc * nc];
            r.read_exact(bytemuck::cast_slice_mut(&mut c_vel))?;
            let mut l = [0u8; 4];
            r.read_exact(&mut l)?;
            let mut enc = vec![0u16; u32::from_le_bytes(l) as usize];
            r.read_exact(bytemuck::cast_slice_mut(&mut enc))?;
            frames.push(PairFrame { time: f32::from_le_bytes(t), c_dens, c_vel, hi: rle_decode(&enc, n * n * n) });
        }
        Ok(PairData { r: rr, nc, n, family, seed, mode, solid, frames })
    }
}

pub fn list_pair_files(dir: &Path, r: usize, mode: u32) -> Vec<std::path::PathBuf> {
    let tag = format!("_r{r}_m{mode}.nfp");
    let mut v: Vec<_> = std::fs::read_dir(dir)
        .map(|d| d.filter_map(|e| e.ok()).map(|e| e.path()).filter(|p| p.to_string_lossy().ends_with(&tag)).collect())
        .unwrap_or_default();
    v.sort();
    v
}
