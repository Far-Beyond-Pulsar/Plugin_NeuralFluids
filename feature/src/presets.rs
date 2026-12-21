//! The procedural density families the network was trained on (Perlin/Worley
//! fBm, plumes, shells, boxes, nebulae, clouds, smoke, sheets, blobs), the same
//! code as `neural-volumetric-renderer`'s `data-gen`, so a preset volume is in
//! the network's distribution. Deterministic in (kind, seed).

use crate::volume::VolumeData;
use glam::Vec3;
use std::f32::consts::TAU;

use crate::rng::Rng;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum VolumeKind {
    Plume,
    Shells,
    Nebula,
    Blocks,
    Clouds,
    Smoke,
    Sheets,
    Blobs,
    // Added for scenes; the network was not trained on these.
    Cumulus,
    Stratus,
    Cirrus,
    Mist,
    Column,
    Ring,
}

impl VolumeKind {
    pub const ALL: [VolumeKind; 14] = [
        VolumeKind::Plume,
        VolumeKind::Shells,
        VolumeKind::Nebula,
        VolumeKind::Blocks,
        VolumeKind::Clouds,
        VolumeKind::Smoke,
        VolumeKind::Sheets,
        VolumeKind::Blobs,
        VolumeKind::Cumulus,
        VolumeKind::Stratus,
        VolumeKind::Cirrus,
        VolumeKind::Mist,
        VolumeKind::Column,
        VolumeKind::Ring,
    ];
}

// ---------------------------------------------------------------------------
// Hash / noise primitives
// ---------------------------------------------------------------------------

#[inline]
fn hash_u32(mut x: u32) -> u32 {
    x ^= x >> 16;
    x = x.wrapping_mul(0x7feb352d);
    x ^= x >> 15;
    x = x.wrapping_mul(0x846ca68b);
    x ^ (x >> 16)
}

#[inline]
fn hash3(x: i32, y: i32, z: i32, seed: u32) -> u32 {
    let h = (x as u32).wrapping_mul(0x8da6b343)
        ^ (y as u32).wrapping_mul(0xd8163841)
        ^ (z as u32).wrapping_mul(0xcb1ab31f)
        ^ seed.wrapping_mul(0x9e3779b9);
    hash_u32(h)
}

#[inline]
fn hash01(h: u32) -> f32 {
    (h & 0x00ff_ffff) as f32 / 16_777_215.0
}

#[inline]
fn fade(t: f32) -> f32 {
    t * t * t * (t * (t * 6.0 - 15.0) + 10.0)
}

#[inline]
fn lerp(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

#[inline]
fn smoothstep(e0: f32, e1: f32, x: f32) -> f32 {
    let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[inline]
fn grad3(h: u32, x: f32, y: f32, z: f32) -> f32 {
    let h = h & 15;
    let u = if h < 8 { x } else { y };
    let v = if h < 4 {
        y
    } else if h == 12 || h == 14 {
        x
    } else {
        z
    };
    (if h & 1 == 0 { u } else { -u }) + (if h & 2 == 0 { v } else { -v })
}

/// Classic improved Perlin gradient noise. Returns roughly [-1, 1].
pub fn perlin3(p: Vec3, seed: u32) -> f32 {
    let xi = p.x.floor();
    let yi = p.y.floor();
    let zi = p.z.floor();
    let xf = p.x - xi;
    let yf = p.y - yi;
    let zf = p.z - zi;
    let (x0, y0, z0) = (xi as i32, yi as i32, zi as i32);
    let u = fade(xf);
    let v = fade(yf);
    let w = fade(zf);

    let c000 = grad3(hash3(x0, y0, z0, seed), xf, yf, zf);
    let c100 = grad3(hash3(x0 + 1, y0, z0, seed), xf - 1.0, yf, zf);
    let c010 = grad3(hash3(x0, y0 + 1, z0, seed), xf, yf - 1.0, zf);
    let c110 = grad3(hash3(x0 + 1, y0 + 1, z0, seed), xf - 1.0, yf - 1.0, zf);
    let c001 = grad3(hash3(x0, y0, z0 + 1, seed), xf, yf, zf - 1.0);
    let c101 = grad3(hash3(x0 + 1, y0, z0 + 1, seed), xf - 1.0, yf, zf - 1.0);
    let c011 = grad3(hash3(x0, y0 + 1, z0 + 1, seed), xf, yf - 1.0, zf - 1.0);
    let c111 = grad3(
        hash3(x0 + 1, y0 + 1, z0 + 1, seed),
        xf - 1.0,
        yf - 1.0,
        zf - 1.0,
    );

    let x00 = lerp(c000, c100, u);
    let x10 = lerp(c010, c110, u);
    let x01 = lerp(c001, c101, u);
    let x11 = lerp(c011, c111, u);
    let y0v = lerp(x00, x10, v);
    let y1v = lerp(x01, x11, v);
    lerp(y0v, y1v, w).clamp(-1.0, 1.0)
}

/// Worley F1 distance (0..~1) for one octave.
pub fn worley_f1(p: Vec3, seed: u32) -> f32 {
    let cell = p.floor();
    let f = p - cell;
    let cx = cell.x as i32;
    let cy = cell.y as i32;
    let cz = cell.z as i32;
    let mut best = f32::MAX;
    for dz in -1..=1 {
        for dy in -1..=1 {
            for dx in -1..=1 {
                let h = hash3(cx + dx, cy + dy, cz + dz, seed);
                let jx = hash01(h);
                let jy = hash01(hash_u32(h.wrapping_add(0x68bc21eb)));
                let jz = hash01(hash_u32(h.wrapping_add(0x02e5be93)));
                let ox = dx as f32 + jx - f.x;
                let oy = dy as f32 + jy - f.y;
                let oz = dz as f32 + jz - f.z;
                let d2 = ox * ox + oy * oy + oz * oz;
                if d2 < best {
                    best = d2;
                }
            }
        }
    }
    best.max(0.0).sqrt().min(1.0)
}

fn seed_offset(seed: u32) -> Vec3 {
    Vec3::new(
        hash01(hash_u32(seed ^ 0x1111_2222)) * 31.7,
        hash01(hash_u32(seed ^ 0x3333_4444)) * 31.7,
        hash01(hash_u32(seed ^ 0x5555_6666)) * 31.7,
    )
}

/// Multi-octave Perlin fBm normalized to [0, 1].
pub fn fbm_perlin(p: Vec3, seed: u32, octaves: u32, lacunarity: f32, gain: f32) -> f32 {
    let off = seed_offset(seed);
    let mut sum = 0.0;
    let mut amp = 1.0;
    let mut freq = 1.0;
    let mut norm = 0.0;
    for o in 0..octaves {
        let s = seed.wrapping_add(o.wrapping_mul(0x9e37_79b1));
        let v = perlin3(p * freq + off, s);
        sum += amp * v;
        norm += amp;
        amp *= gain;
        freq *= lacunarity;
    }
    (0.5 + 0.5 * sum / norm.max(1e-6)).clamp(0.0, 1.0)
}

/// Multi-octave Worley cloud fBm normalized to [0, 1]. Higher values are
/// near feature points ("billows").
pub fn fbm_worley(p: Vec3, seed: u32, octaves: u32, lacunarity: f32, gain: f32) -> f32 {
    let off = seed_offset(seed);
    let mut sum = 0.0;
    let mut amp = 1.0;
    let mut freq = 1.0;
    let mut norm = 0.0;
    for o in 0..octaves {
        let s = seed.wrapping_add(o.wrapping_mul(0x85eb_ca6b));
        let f1 = worley_f1(p * freq + off, s);
        // Invert F1 and shape it so feature points become dense round cores.
        let v = (1.0 - f1).powf(0.85);
        sum += amp * v;
        norm += amp;
        amp *= gain;
        freq *= lacunarity;
    }
    (sum / norm.max(1e-6)).clamp(0.0, 1.0)
}

// ---------------------------------------------------------------------------
// Density shapes
// ---------------------------------------------------------------------------

/// Rising turbulent plume with a stem and a turbulent mushroom-like cap.
pub fn density_plume(p: Vec3, seed: u32) -> f32 {
    let mut rng = Rng::new(u64::from(seed).wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ 0x51ed_270b);
    let ph1 = rng.range(0.0, TAU);
    let ph2 = rng.range(0.0, TAU);
    let cx_off = rng.range(-0.07, 0.07);
    let cz_off = rng.range(-0.07, 0.07);
    let tilt_x = rng.range(-0.14, 0.14);
    let tilt_z = rng.range(-0.14, 0.14);
    let swirl = rng.range(0.06, 0.12);
    let freq = rng.range(2.9, 3.8);
    let cap_size = rng.range(0.15, 0.21);
    let cap_start = rng.range(0.47, 0.57);

    let t = (p.y - 0.05) / 0.90;
    if !(0.0..=1.0).contains(&t) {
        return 0.0;
    }
    let bend = smoothstep(0.02, 0.75, t);
    let cx = 0.5 + cx_off + tilt_x * (t - 0.5) + swirl * (t * 5.6 + ph1).sin() * bend;
    let cz = 0.5 + cz_off + tilt_z * (t - 0.5) + swirl * (t * 5.1 + ph2).cos() * bend;
    let dx = p.x - cx;
    let dz = p.z - cz;
    let rad = (dx * dx + dz * dz).sqrt();

    let cap = smoothstep(cap_start, 0.74, t) * (1.0 - smoothstep(0.90, 1.0, t));
    let width = lerp(0.040, 0.125, smoothstep(0.0, 0.60, t)) + cap_size * cap;
    // Lobed cap silhouette so the plume is not a perfect mushroom.
    let ang = dz.atan2(dx);
    let lobes = 0.74 + 0.26 * (ang * 3.0 + t * 7.0 + ph1).sin() * (ang * 5.0 - t * 4.0 + ph2).cos();
    let envelope = (-(rad / width).powi(2) * 1.9).exp()
        * smoothstep(0.0, 0.06, t)
        * (1.0 - smoothstep(0.92, 1.0, t));

    let np = Vec3::new(
        p.x * freq + ph1 * 0.7,
        p.y * freq * 0.62,
        p.z * freq + ph2 * 0.7,
    );
    let n = fbm_perlin(np, seed ^ 0x1234_5678, 5, 2.03, 0.52);
    let w = fbm_worley(p * (freq * 0.92), seed ^ 0x8765_4321, 3, 2.1, 0.55);
    let n_fine = fbm_perlin(
        np * 2.6 + Vec3::splat(3.1),
        seed ^ 0x2468_ace0,
        4,
        2.1,
        0.55,
    );
    let w_fine = fbm_worley(p * (freq * 2.1), seed ^ 0x1357_9bdf, 3, 2.15, 0.55);
    let billow = 0.40 * n + 0.45 * w + 0.25 * n_fine + 0.25 * w_fine;
    let detail = smoothstep(0.68, 0.93, billow + 0.05 * cap);
    let carve = smoothstep(0.42, 0.68, 0.55 * w_fine + 0.45 * n_fine);
    let haze = smoothstep(0.40, 0.72, billow);
    let wisps = smoothstep(0.62, 0.88, w_fine * 0.6 + n_fine * 0.5);

    let core_r = (width * 0.34).max(0.016);
    let core = (-(rad / core_r).powi(2) * 2.2).exp()
        * 0.55
        * smoothstep(0.02, 0.12, t)
        * (1.0 - smoothstep(0.70, 0.96, t));
    let d = envelope * lobes * (0.06 * haze + 1.90 * detail * detail) * (0.20 + 0.80 * carve)
        + 0.50 * envelope * wisps
        + core * (0.45 + 0.55 * n);
    d.clamp(0.0, 1.0)
}

#[inline]
fn sd_round_box(p: Vec3, center: Vec3, half: Vec3, round: f32) -> f32 {
    let q = (p - center).abs() - half + Vec3::splat(round);
    let outside = q.max(Vec3::ZERO).length();
    let inside = q.x.max(q.y).max(q.z).min(0.0);
    outside + inside - round
}

/// Nested distorted spherical shells with noisy erosion and a bright inner core.
pub fn density_shells(p: Vec3, seed: u32) -> f32 {
    let mut rng = Rng::new(u64::from(seed).wrapping_mul(0xd1b5_4a32_d192_ed03) ^ 0xa53c_9e1f);
    let center = Vec3::new(
        0.5 + rng.range(-0.035, 0.035),
        0.5 + rng.range(-0.035, 0.035),
        0.5 + rng.range(-0.035, 0.035),
    );
    let stretch = Vec3::new(
        rng.range(0.93, 1.07),
        rng.range(0.90, 1.10),
        rng.range(0.93, 1.07),
    );
    let warp_amp = rng.range(0.16, 0.25);
    let base_r = rng.range(0.160, 0.190);
    let gap = rng.range(0.085, 0.105);
    let thick = rng.range(0.008, 0.013);

    let rel = (p - center) * stretch;
    let r = rel.length();
    if r > 0.56 {
        return 0.0;
    }
    let n_low = fbm_perlin(p * 2.6, seed ^ 0x0f0f_1111, 3, 2.0, 0.5) * 2.0 - 1.0;
    let rw = r * (1.0 + warp_amp * n_low) + 0.014 * n_low;
    let coverage = fbm_perlin(p * 5.2, seed ^ 0x2222_3333, 4, 2.02, 0.55);
    let w = fbm_worley(p * 7.5, seed ^ 0x4444_5555, 3, 2.05, 0.52);
    let fine = fbm_perlin(p * 13.0, seed ^ 0x6666_7777, 3, 2.1, 0.5);
    let cloud = 0.50 * coverage + 0.38 * w + 0.12 * fine;
    let ang = rel.z.atan2(rel.x);
    let elev = (rel.y / r.max(1e-4)).clamp(-1.0, 1.0).asin();

    let mut d = 0.0f32;
    for i in 0..3 {
        let r_i = base_r + gap * i as f32 + 0.010 * (i as f32 * 2.1 + n_low * 1.2).sin();
        let th_i = thick * (1.0 - 0.15 * i as f32);
        let shell = (-((rw - r_i) / th_i).powi(2)).exp();
        let mask = smoothstep(
            0.46,
            0.70,
            cloud + 0.05 * (2 - i) as f32 + 0.10 * (ang * 4.0 + elev * 3.0 + i as f32).sin(),
        );
        d += shell * (0.08 + 1.05 * mask) * (1.0 - 0.10 * i as f32);
    }
    // Inner luminous core.
    let core = (-(r / 0.065).powi(2) * 2.4).exp() * (0.45 + 0.55 * coverage);
    d += 0.90 * core;
    // Soft outer halo.
    let halo = (-((r - 0.42) / 0.045).powi(2)).exp() * 0.12 * smoothstep(0.50, 0.85, cloud);
    d += halo;
    (d * 0.90).clamp(0.0, 1.0)
}

/// Hybrid Perlin/Worley cloud nebula inside an ellipsoidal envelope.
pub fn density_nebula(p: Vec3, seed: u32) -> f32 {
    let mut rng = Rng::new(u64::from(seed).wrapping_mul(0xc2b2_ae3d_27d4_eb4f) ^ 0x7a11_0c0d);
    let center = Vec3::new(
        0.5 + rng.range(-0.04, 0.04),
        0.5 + rng.range(-0.04, 0.04),
        0.5 + rng.range(-0.04, 0.04),
    );
    let stretch = Vec3::new(
        rng.range(0.90, 1.10),
        rng.range(1.02, 1.22),
        rng.range(0.95, 1.12),
    );
    let cutoff = rng.range(0.43, 0.50);
    let freq = rng.range(3.4, 4.3);
    let rel = (p - center) * stretch;
    let r = rel.length();
    if r > cutoff + 0.08 {
        return 0.0;
    }
    let n_low = fbm_perlin(p * 2.2, seed ^ 0x7070_8080, 3, 2.0, 0.5) * 2.0 - 1.0;
    let rw = r * (1.0 + 0.30 * n_low);
    let falloff = 1.0 - smoothstep(0.12, cutoff, rw);
    let n = fbm_perlin(p * (freq * 1.15), seed ^ 0x1010_2020, 5, 2.02, 0.55);
    let w = fbm_worley(p * freq, seed ^ 0x3030_4040, 4, 2.06, 0.52);
    let rn = fbm_perlin(p * (freq * 0.80), seed ^ 0x5050_6060, 4, 2.0, 0.5);
    let ridged = 1.0 - (rn * 2.0 - 1.0).abs();
    let fine = fbm_perlin(p * (freq * 2.3), seed ^ 0x9090_a0a0, 4, 2.1, 0.55);
    let mixv = 0.38 * n + 0.30 * w + 0.32 * ridged;
    let wisps = smoothstep(0.58, 0.86, mixv + 0.08 * falloff);
    let cores = smoothstep(0.72, 0.92, w * 0.72 + n * 0.38) * 0.70;
    let filaments = smoothstep(0.64, 0.88, fine * 0.6 + ridged * 0.5) * wisps * 0.55;
    let d = falloff * (0.95 * wisps + cores + filaments);
    d.clamp(0.0, 1.0)
}

/// Rounded boxes unioned into a small sculpture, eroded by noise and fBm.
pub fn density_blocks(p: Vec3, seed: u32) -> f32 {
    let mut rng = Rng::new(u64::from(seed).wrapping_mul(0x94d0_49bb_1331_11eb) ^ 0xb10c_5b10);
    // A stepped tower with side wings, built from rounded boxes.
    let mut boxes: [(Vec3, Vec3); 5] = [(Vec3::ZERO, Vec3::ZERO); 5];
    let base_c = Vec3::new(
        0.5 + rng.range(-0.03, 0.03),
        0.20,
        0.5 + rng.range(-0.03, 0.03),
    );
    let base_h = Vec3::new(
        rng.range(0.18, 0.22),
        rng.range(0.13, 0.16),
        rng.range(0.18, 0.22),
    );
    boxes[0] = (base_c, base_h);
    let tower_h = Vec3::new(
        rng.range(0.09, 0.12),
        rng.range(0.16, 0.20),
        rng.range(0.09, 0.12),
    );
    boxes[1] = (
        Vec3::new(
            base_c.x + rng.range(-0.04, 0.04),
            base_c.y + base_h.y + tower_h.y * 0.9,
            base_c.z + rng.range(-0.04, 0.04),
        ),
        tower_h,
    );
    let side_h = Vec3::new(
        rng.range(0.08, 0.11),
        rng.range(0.10, 0.14),
        rng.range(0.10, 0.14),
    );
    boxes[2] = (
        Vec3::new(
            base_c.x + base_h.x + side_h.x * 0.85,
            side_h.y + 0.04,
            base_c.z + rng.range(-0.06, 0.06),
        ),
        side_h,
    );
    boxes[3] = (
        Vec3::new(
            base_c.x - base_h.x - side_h.x * 0.85,
            side_h.y + 0.04,
            base_c.z + rng.range(-0.06, 0.06),
        ),
        Vec3::new(side_h.z, side_h.y * 0.85, side_h.x),
    );
    let ledge_h = Vec3::new(
        rng.range(0.14, 0.18),
        rng.range(0.035, 0.05),
        rng.range(0.14, 0.18),
    );
    boxes[4] = (
        Vec3::new(
            base_c.x + rng.range(-0.05, 0.05),
            base_c.y + base_h.y + tower_h.y * 1.8 + ledge_h.y * 0.8,
            base_c.z + rng.range(-0.05, 0.05),
        ),
        ledge_h,
    );
    // Keep every box fully inside the unit cube.
    for b in &mut boxes {
        let lim = Vec3::new(0.42, 0.42, 0.42);
        b.0 = b.0.clamp(Vec3::splat(0.08) + b.1, Vec3::splat(0.92) - b.1);
        b.1 = b.1.min(lim).max(Vec3::splat(0.035));
        b.0 = b.0.clamp(Vec3::splat(0.06) + b.1, Vec3::splat(0.94) - b.1);
    }

    let n = fbm_perlin(p * 6.2, seed ^ 0x1212_3434, 4, 2.02, 0.52) - 0.5;
    let w = fbm_worley(p * 7.8, seed ^ 0x5656_7878, 3, 2.05, 0.5);
    let fine = fbm_perlin(p * 15.0, seed ^ 0x9a9a_bcbc, 3, 2.1, 0.5) - 0.5;
    let erosion = n * 0.035 + (w - 0.5) * 0.025 + fine * 0.012;

    let mut dmax = 0.0f32;
    for (i, (c, h)) in boxes.iter().enumerate() {
        let sdf = sd_round_box(p, *c, *h, 0.018) - erosion;
        let inside = 1.0 - smoothstep(-0.002, 0.004, sdf);
        let mottle = 0.45 + 0.55 * smoothstep(0.30, 0.72, 0.6 * w + 0.4 * n + 0.15 * fine);
        let layer = if i == 0 { 0.90 } else { 1.0 };
        dmax = dmax.max(inside * mottle * layer);
    }
    // Ground mist around the sculpture base.
    let mist_env = (-((p.y - 0.055) / 0.055).powi(2)).exp()
        * smoothstep(
            0.36,
            0.72,
            fbm_perlin(
                Vec3::new(p.x * 3.0, 0.3, p.z * 3.0),
                seed ^ 0xabcd_ef01,
                4,
                2.0,
                0.55,
            ),
        );
    let radial = ((p.x - 0.5).powi(2) + (p.z - 0.5).powi(2)).sqrt();
    let mist = mist_env * (1.0 - smoothstep(0.28, 0.45, radial)) * 0.16;
    (dmax + mist * (1.0 - dmax)).clamp(0.0, 1.0)
}

/// Puffy cumulus cloud: a noisy ellipsoid filled with billowy fBm.
pub fn density_clouds(p: Vec3, seed: u32) -> f32 {
    let mut rng = Rng::new(u64::from(seed).wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ 0xc10d_5eed);
    let center = Vec3::new(
        0.5 + rng.range(-0.05, 0.05),
        0.52 + rng.range(-0.04, 0.04),
        0.5 + rng.range(-0.05, 0.05),
    );
    let radii = Vec3::new(
        rng.range(0.28, 0.36),
        rng.range(0.16, 0.22),
        rng.range(0.26, 0.34),
    );
    let freq = rng.range(3.0, 4.0);
    let rel = (p - center) / radii;
    let r = rel.length();
    if r > 1.35 {
        return 0.0;
    }
    let n_low = fbm_perlin(p * 2.4, seed ^ 0x1111_aaaa, 3, 2.0, 0.5) * 2.0 - 1.0;
    let rw = r * (1.0 + 0.28 * n_low);
    let env = 1.0 - smoothstep(0.55, 1.0, rw);
    let n = fbm_perlin(p * freq, seed ^ 0x2222_bbbb, 5, 2.03, 0.55);
    let w = fbm_worley(p * (freq * 0.9), seed ^ 0x3333_cccc, 4, 2.08, 0.55);
    let fine = fbm_perlin(p * (freq * 2.4), seed ^ 0x4444_dddd, 3, 2.1, 0.5);
    let billow = 0.42 * n + 0.40 * w + 0.18 * fine;
    let body = smoothstep(0.36, 0.72, billow + 0.18 * env);
    let detail = smoothstep(0.55, 0.85, w * 0.6 + fine * 0.5);
    let d = env * (0.85 * body * body + 0.35 * detail * body);
    d.clamp(0.0, 1.0)
}

/// Thin, twisting smoke column with wispy filaments and holes.
pub fn density_smoke(p: Vec3, seed: u32) -> f32 {
    let mut rng = Rng::new(u64::from(seed).wrapping_mul(0xbf58_476d_1ce4_e5b9) ^ 0x5a0c_e001);
    let ph1 = rng.range(0.0, TAU);
    let ph2 = rng.range(0.0, TAU);
    let cx_off = rng.range(-0.08, 0.08);
    let cz_off = rng.range(-0.08, 0.08);
    let sway = rng.range(0.10, 0.18);
    let freq = rng.range(3.6, 4.6);
    let t = (p.y - 0.04) / 0.92;
    if !(0.0..=1.0).contains(&t) {
        return 0.0;
    }
    let bend = smoothstep(0.0, 0.85, t);
    let cx = 0.5 + cx_off + sway * (t * 6.5 + ph1).sin() * bend;
    let cz = 0.5 + cz_off + sway * (t * 5.7 + ph2).cos() * bend;
    let dx = p.x - cx;
    let dz = p.z - cz;
    let rad = (dx * dx + dz * dz).sqrt();
    let width = lerp(0.035, 0.16, smoothstep(0.0, 0.85, t));
    let env = (-(rad / width).powi(2) * 1.7).exp()
        * smoothstep(0.0, 0.08, t)
        * (1.0 - smoothstep(0.86, 1.0, t));
    let np = Vec3::new(p.x * freq + ph1, p.y * freq * 0.55, p.z * freq + ph2);
    let n = fbm_perlin(np, seed ^ 0x1234_9999, 5, 2.04, 0.55);
    let w = fbm_worley(p * (freq * 0.95), seed ^ 0x8765_8888, 4, 2.1, 0.55);
    let rn = fbm_perlin(p * (freq * 1.6), seed ^ 0xabcd_7777, 4, 2.05, 0.52);
    let ridged = 1.0 - (rn * 2.0 - 1.0).abs();
    let wisp = smoothstep(0.48, 0.80, 0.40 * n + 0.35 * w + 0.30 * ridged);
    let holes = smoothstep(0.38, 0.60, 0.55 * w + 0.45 * n);
    let d = env * (0.25 + 0.95 * wisp) * holes;
    d.clamp(0.0, 1.0)
}

/// Three wavy, perforated membranes stacked along Y.
pub fn density_sheets(p: Vec3, seed: u32) -> f32 {
    let mut rng = Rng::new(u64::from(seed).wrapping_mul(0x94d0_49bb_1331_11eb) ^ 0x5bee_7001);
    let freq = rng.range(3.0, 4.2);
    let warp = rng.range(0.10, 0.16);
    let ph = rng.range(0.0, TAU);
    let n_low = fbm_perlin(p * 2.0, seed ^ 0x1111_2222, 3, 2.0, 0.5) * 2.0 - 1.0;
    let n_mid = fbm_perlin(p * 4.5, seed ^ 0x3333_4444, 4, 2.02, 0.55);
    let w = fbm_worley(p * 5.5, seed ^ 0x5555_6666, 3, 2.05, 0.5);
    let fine = fbm_perlin(p * 11.0, seed ^ 0x7777_8888, 3, 2.1, 0.5);
    let mut d = 0.0f32;
    for i in 0..3 {
        let off = 0.28 + 0.22 * i as f32 + 0.05 * (i as f32 * 1.7 + ph).sin();
        let y = p.y
            - off
            - warp
                * (p.x * freq + ph + i as f32 * 1.3).sin()
                * (p.z * freq * 0.8 + i as f32 * 2.1).cos()
            - 0.06 * n_low;
        let th = 0.018 + 0.008 * i as f32;
        let sheet = (-(y / th).powi(2)).exp();
        let mask = smoothstep(
            0.42,
            0.68,
            0.55 * n_mid + 0.45 * w + 0.10 * fine + 0.08 * i as f32,
        );
        d += sheet * (0.10 + 0.95 * mask);
    }
    let r = ((p.x - 0.5).powi(2) + (p.z - 0.5).powi(2)).sqrt();
    let fall = 1.0 - smoothstep(0.30, 0.46, r);
    (d * fall * 0.85).clamp(0.0, 1.0)
}

/// Several overlapping rounded blobs with noisy, mottled surfaces.
pub fn density_blobs(p: Vec3, seed: u32) -> f32 {
    let mut rng = Rng::new(u64::from(seed).wrapping_mul(0xd1b5_4a32_d192_ed03) ^ 0xb10b_5001);
    let n_low = fbm_perlin(p * 2.8, seed ^ 0x1111_3333, 3, 2.0, 0.5) * 2.0 - 1.0;
    let n = fbm_perlin(p * 6.0, seed ^ 0x2222_4444, 4, 2.02, 0.52);
    let w = fbm_worley(p * 7.0, seed ^ 0x3333_5555, 3, 2.05, 0.5);
    let fine = fbm_perlin(p * 14.0, seed ^ 0x4444_6666, 3, 2.1, 0.5);
    let mut d = 0.0f32;
    for _ in 0..6 {
        let c = Vec3::new(
            rng.range(0.24, 0.76),
            rng.range(0.22, 0.78),
            rng.range(0.24, 0.76),
        );
        let r = rng.range(0.09, 0.20);
        let stretch = Vec3::new(
            rng.range(0.85, 1.15),
            rng.range(0.85, 1.15),
            rng.range(0.85, 1.15),
        );
        let rel = (p - c) * stretch;
        let dist = rel.length() * (1.0 + 0.22 * n_low) + 0.03 * (n - 0.5);
        let sdf = dist - r;
        let inside = 1.0 - smoothstep(-0.012, 0.012, sdf);
        let mottle = 0.35 + 0.65 * smoothstep(0.25, 0.75, 0.55 * w + 0.45 * n + 0.15 * fine);
        d = d.max(inside * mottle);
    }
    d.clamp(0.0, 1.0)
}

// ── Scene shapes ─────────────────────────────────────────────────────────────

/// A fair-weather cloud: a flat base under a dome of billows, its edges eroded.
pub fn density_cumulus(p: Vec3, seed: u32) -> f32 {
    let mut rng = Rng::new(u64::from(seed).wrapping_mul(0x9e6c_63d0_876a_68f5) ^ 0xc0d1);
    let base = 0.32;
    let mut body = f32::MAX;
    for i in 0..11 {
        // A few large lobes low down, smaller ones piled on top of them.
        let high = i as f32 / 10.0;
        let spread = 0.27 * (1.0 - 0.55 * high);
        let centre = Vec3::new(
            0.5 + rng.range(-spread, spread),
            base + 0.04 + 0.30 * high + rng.range(-0.03, 0.03),
            0.5 + rng.range(-spread, spread) * 0.8,
        );
        let radius = rng.range(0.11, 0.17) * (1.0 - 0.35 * high);
        body = body.min((p - centre).length() - radius);
    }
    let billow = fbm_worley(p * 7.0, seed ^ 0x0c1d, 4, 2.1, 0.55);
    let fine = fbm_perlin(p * 17.0, seed ^ 0x2e3f, 3, 2.1, 0.55);
    let shape = body - (billow - 0.55) * 0.17 - (fine - 0.5) * 0.05;
    let floor = smoothstep(base - 0.015, base + 0.05, p.y);
    ((1.0 - smoothstep(-0.035, 0.012, shape)) * floor * (0.6 + 0.4 * billow)).clamp(0.0, 1.0)
}

/// Fades a layer out toward the box's sides.
fn side_fade(p: Vec3) -> f32 {
    let x = smoothstep(0.0, 0.18, p.x.min(1.0 - p.x));
    x * smoothstep(0.0, 0.18, p.z.min(1.0 - p.z))
}

/// A broken overcast layer.
pub fn density_stratus(p: Vec3, seed: u32) -> f32 {
    let n = fbm_perlin(p * Vec3::new(4.0, 7.0, 4.0), seed ^ 0x57a7, 5, 2.02, 0.55);
    let w = fbm_worley(p * 6.0, seed ^ 0x57b8, 3, 2.1, 0.55);
    let layer = (-((p.y - 0.5 + (n - 0.5) * 0.12) / 0.09).powi(2)).exp();
    (layer * smoothstep(0.46, 0.72, 0.6 * n + 0.4 * w) * side_fade(p)).clamp(0.0, 1.0)
}

/// High, thin streaks drawn out along x.
pub fn density_cirrus(p: Vec3, seed: u32) -> f32 {
    let warp = fbm_perlin(p * 2.4, seed ^ 0xc122, 3, 2.0, 0.5) - 0.5;
    let q = Vec3::new(p.x * 2.2, p.y * 9.0, (p.z + warp * 0.35) * 15.0);
    let streak = fbm_perlin(q, seed ^ 0xc233, 5, 2.05, 0.58);
    let patch = fbm_perlin(p * 3.0, seed ^ 0xc344, 3, 2.0, 0.5);
    let layer = (-((p.y - 0.55 - warp * 0.2) / 0.06).powi(2)).exp();
    let d = layer * smoothstep(0.52, 0.76, streak) * smoothstep(0.42, 0.62, patch);
    (d * side_fade(p)).clamp(0.0, 1.0)
}

/// Ground mist: thickest at the bottom, lifting in patches.
pub fn density_mist(p: Vec3, seed: u32) -> f32 {
    let n = fbm_perlin(p * Vec3::new(4.5, 8.0, 4.5), seed ^ 0x3157, 5, 2.02, 0.55);
    let height = 0.08 + 0.42 * smoothstep(0.35, 0.72, n);
    let d = (1.0 - smoothstep(height * 0.35, height, p.y)) * (0.35 + 0.65 * n);
    (d * side_fade(p)).clamp(0.0, 1.0)
}

/// A column of smoke that widens and breaks up as it rises.
pub fn density_column(p: Vec3, seed: u32) -> f32 {
    let t = p.y;
    let sway = Vec3::new(
        fbm_perlin(Vec3::new(t * 3.0, 0.3, 0.0), seed ^ 0x01, 3, 2.0, 0.5) - 0.5,
        0.0,
        fbm_perlin(Vec3::new(t * 3.0, 4.7, 0.0), seed ^ 0x02, 3, 2.0, 0.5) - 0.5,
    ) * (0.55 * t);
    let r = Vec3::new(p.x - 0.5 - sway.x, 0.0, p.z - 0.5 - sway.z).length();
    let width = 0.05 + 0.19 * t;
    let billow = fbm_worley(p * 8.0, seed ^ 0x03, 4, 2.1, 0.55);
    let body = 1.0 - smoothstep(width * 0.4, width, r - (billow - 0.55) * 0.16);
    let ends = smoothstep(0.02, 0.08, t) * (1.0 - smoothstep(0.78, 0.97, t));
    (body * ends * smoothstep(0.30, 0.75, billow) * (1.0 - 0.45 * t)).clamp(0.0, 1.0)
}

/// A billowing smoke ring.
pub fn density_ring(p: Vec3, seed: u32) -> f32 {
    let c = p - Vec3::splat(0.5);
    let around = (c.x * c.x + c.z * c.z).sqrt() - 0.28;
    let tube = (around * around + c.y * c.y).sqrt();
    let billow = fbm_worley(p * 9.0, seed ^ 0x41, 4, 2.1, 0.55);
    let fine = fbm_perlin(p * 14.0, seed ^ 0x42, 3, 2.1, 0.55);
    let d = tube - (billow - 0.55) * 0.14 - (fine - 0.5) * 0.04;
    ((1.0 - smoothstep(0.055, 0.115, d)) * (0.45 + 0.55 * billow)).clamp(0.0, 1.0)
}

/// Evaluate the selected procedural density at `p` in [0, 1]^3.
pub fn density_at(kind: VolumeKind, seed: u32, p: Vec3) -> f32 {
    let d = match kind {
        VolumeKind::Plume => density_plume(p, seed),
        VolumeKind::Shells => density_shells(p, seed),
        VolumeKind::Nebula => density_nebula(p, seed),
        VolumeKind::Blocks => density_blocks(p, seed),
        VolumeKind::Clouds => density_clouds(p, seed),
        VolumeKind::Smoke => density_smoke(p, seed),
        VolumeKind::Sheets => density_sheets(p, seed),
        VolumeKind::Blobs => density_blobs(p, seed),
        VolumeKind::Cumulus => density_cumulus(p, seed),
        VolumeKind::Stratus => density_stratus(p, seed),
        VolumeKind::Cirrus => density_cirrus(p, seed),
        VolumeKind::Mist => density_mist(p, seed),
        VolumeKind::Column => density_column(p, seed),
        VolumeKind::Ring => density_ring(p, seed),
    };
    if d.is_finite() {
        d.clamp(0.0, 1.0)
    } else {
        0.0
    }
}

/// A cubic volume of `dim` voxels a side, its peak density normalised to 1 (the
/// component's density sets the extinction). CPU work of tens of milliseconds to
/// seconds: call it off the frame.
pub fn generate_volume(kind: VolumeKind, seed: u32, dim: u32) -> VolumeData {
    let n = dim as usize;
    let f: Vec<f32> = (0..n * n * n)
        .map(|idx| {
            let p = Vec3::new(
                ((idx % n) as f32 + 0.5) / n as f32,
                (((idx / n) % n) as f32 + 0.5) / n as f32,
                ((idx / (n * n)) as f32 + 0.5) / n as f32,
            );
            density_at(kind, seed, p)
        })
        .collect();
    let max = f.iter().fold(0.0f32, |m, &v| m.max(v));
    let inv = if max > 1e-5 { 1.0 / max } else { 0.0 };
    VolumeData {
        name: format!("{kind:?}"),
        dims: [dim, dim, dim],
        data: f
            .iter()
            .map(|v| ((v * inv).clamp(0.0, 1.0) * 255.0).round() as u8)
            .collect(),
    }
}
