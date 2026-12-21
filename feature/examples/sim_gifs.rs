//! Draws the README's simulation-situation GIFs into `docs/images/`:
//!
//! ```text
//! cargo run --release -p helio-pass-neural-fluids --example sim_gifs
//! ```
//!
//! Each situation steps the same CPU mirror of `shaders/neural_fluids_march.wgsl`
//! that `readme_charts` draws stills with — the plugin's density presets and its
//! frozen network (`weights.eval_cpu`) — over volume rows that drift, rise, mix
//! and are pushed around colliders the way the GPU simulation advects them. The
//! motion is periodic (every warp is a sine of the frame's phase), so each GIF
//! loops. They are not frames from the engine.

use std::io::BufWriter;
use std::path::{Path, PathBuf};

use glam::Vec3;
use helio_pass_neural_fluids::presets::{generate_volume, VolumeKind};
use helio_pass_neural_fluids::volume::{build_mip_bytes, MipMode};
use helio_pass_neural_fluids::weights::MlpWeights;
use image::{Delay, Frame as AnimFrame};
use image::codecs::gif::{GifEncoder, Repeat};
use image::RgbaImage;

const TAU: f32 = std::f32::consts::TAU;
const PI: f32 = std::f32::consts::PI;
const SIDE: usize = 128;
const WIDTH: usize = 480;
const HEIGHT: usize = 320;
/// Rays along each side of a pixel.
const SUPERSAMPLE: usize = 2;
const STEPS: usize = 128;
const FRAMES: usize = 30;
/// One frame's delay in milliseconds; the loop is `FRAMES` of them.
const DELAY_MS: u32 = 66;
/// The situations carry at most two rows; the march keeps its densities on the
/// stack.
const MAX_VOLS: usize = 4;

// ---------------------------------------------------------------------------
// The density shapes and the network, as the march reads them
// ---------------------------------------------------------------------------

struct Shape {
    mips: Vec<Vec<u8>>,
}

impl Shape {
    fn new(kind: VolumeKind) -> Self {
        let volume = generate_volume(kind, 1, SIDE as u32);
        Self {
            mips: build_mip_bytes(volume.dims, &volume.data, MipMode::Average),
        }
    }

    /// Trilinear, 0 outside the box, as `shape_at` in the shader.
    fn at(&self, p: Vec3, level: usize) -> f32 {
        if p.min_element() < 0.0 || p.max_element() > 1.0 {
            return 0.0;
        }
        let n = SIDE >> level;
        let data = &self.mips[level];
        let t = (p * n as f32 - 0.5).clamp(Vec3::ZERO, Vec3::splat((n - 1) as f32));
        let (i, f) = (t.floor(), t - t.floor());
        let mut sum = 0.0;
        for corner in 0..8usize {
            let o = [corner & 1, (corner >> 1) & 1, corner >> 2];
            let c = |a: usize| (i[a] as usize + o[a]).min(n - 1);
            let w = |a: usize| if o[a] == 1 { f[a] } else { 1.0 - f[a] };
            sum += data[c(0) + n * (c(1) + n * c(2))] as f32 * w(0) * w(1) * w(2);
        }
        sum / 255.0
    }
}

/// One fluid volume: a density shape in a scene-space box, with the medium a
/// volume row carries — extinction, anisotropy, albedo and its
/// multiple-scattering strength, emission.
struct Vol {
    shape: Shape,
    center: Vec3,
    /// Half extents in metres, as the row's `extent`.
    half: Vec3,
    /// Extinction per metre where the shape is densest, as the row's `density`.
    sigma: f32,
    anisotropy: f32,
    albedo: Vec3,
    /// The row's multiple-scattering strength (its albedo's w).
    ms: f32,
    /// The row's emission per metre, gated by `emit` (the fire's glow lives at
    /// a plume's base).
    emission: Vec3,
    emit: fn(Vec3) -> f32,
}

/// A row's motion over the loop: every warp is a sine of the frame's phase, so
/// the GIFs loop seamlessly.
#[derive(Clone, Copy)]
enum Motion {
    Still,
    /// Fog sloshing sideways, the shear growing with height.
    Slosh,
    /// A plume's travelling wave, reading as rise.
    Rise,
    /// A dense medium's surface waves.
    Waves,
    /// The whole medium sliding along an axis, back and forth.
    Push(f32),
}

fn warp(m: Motion, q: Vec3, t: f32) -> Vec3 {
    let phase = TAU * t;
    match m {
        Motion::Still => q,
        Motion::Slosh => q + Vec3::new(0.07 * (phase + q.y * 3.0).sin(), 0.0, 0.0),
        Motion::Rise => q + Vec3::new(0.10 * (phase - q.y * 6.0).sin(), 0.02 * phase.sin(), 0.0),
        Motion::Waves => q
            + Vec3::new(
                0.03 * (2.0 * phase + q.y * 4.0).sin(),
                0.06 * (phase + q.x * 7.0).sin(),
                0.0,
            ),
        Motion::Push(a) => q + Vec3::new(a * phase.sin(), 0.0, 0.0),
    }
}

/// A placed obstacle row: the box the medium holds no density in (the join's
/// hard wall), its push fading over `softness` and scaled by `strength`, as the
/// obstacle rows carry them.
struct Obs {
    center: Vec3,
    half: Vec3,
    softness: f32,
    strength: f32,
}

/// The medium's density at a scene point at the loop's phase `t`: the shape
/// sampled through the row's box transform, warped by its motion, and cleared
/// inside any placed obstacle.
fn density(v: &Vol, obs: &[Obs], m: Motion, p: Vec3, t: f32) -> f32 {
    let q = (p - (v.center - v.half)) / (2.0 * v.half);
    let d = v.shape.at(warp(m, q, t), 0);
    if d <= 0.0 {
        return 0.0;
    }
    let mut d = d;
    for o in obs {
        // Outside distance per axis; the push fades from the box's face out.
        let outside = ((p - o.center).abs() - o.half).max_element();
        let s = (outside / o.softness).clamp(0.0, 1.0);
        let fade = s * s * (3.0 - 2.0 * s);
        d *= 1.0 - o.strength * (1.0 - fade);
    }
    d
}

// ---------------------------------------------------------------------------
// The scene: one sun, a sky, a ground, and obstacle boxes to shade
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
struct Light {
    sun_dir: Vec3,
    sun: Vec3,
    zenith: Vec3,
    horizon: Vec3,
}

fn sky(light: &Light, dir: Vec3) -> Vec3 {
    let up = dir.y.max(0.0);
    let base = light.horizon.lerp(light.zenith, up.powf(0.55));
    let toward = dir.dot(light.sun_dir).max(0.0);
    base + light.sun * (0.012 * toward.powf(8.0) + 0.05 * toward.powf(256.0))
}

fn hash(x: i32, z: i32) -> f32 {
    let mut h = (x as u32).wrapping_mul(0x8da6_b343) ^ (z as u32).wrapping_mul(0xcb1a_b31f);
    h = (h ^ (h >> 15)).wrapping_mul(0x846c_a68b);
    (h >> 16) as f32 / 65_535.0
}

fn noise(x: f32, z: f32) -> f32 {
    let (ix, iz) = (x.floor() as i32, z.floor() as i32);
    let (fx, fz) = (x - x.floor(), z - z.floor());
    let (u, v) = (fx * fx * (3.0 - 2.0 * fx), fz * fz * (3.0 - 2.0 * fz));
    let a = hash(ix, iz) + (hash(ix + 1, iz) - hash(ix, iz)) * u;
    let b = hash(ix, iz + 1) + (hash(ix + 1, iz + 1) - hash(ix, iz)) * u;
    a + (b - a) * v
}

/// The ray's entry and exit through a volume's box, or `None` when it misses.
fn slab(v: &Vol, from: Vec3, dir: Vec3) -> Option<(f32, f32)> {
    let (mut lo, mut hi) = (f32::NEG_INFINITY, f32::INFINITY);
    for k in 0..3 {
        let (c, h) = (v.center[k], v.half[k]);
        let (o, d) = (from[k], dir[k]);
        if d.abs() < 1e-7 {
            if o < c - h || o > c + h {
                return None;
            }
            continue;
        }
        let mut t1 = (c - h - o) / d;
        let mut t2 = (c + h - o) / d;
        if t1 > t2 {
            std::mem::swap(&mut t1, &mut t2);
        }
        lo = lo.max(t1);
        hi = hi.min(t2);
    }
    if hi < lo {
        None
    } else {
        Some((lo.max(0.0), hi))
    }
}

/// What the rows let through from `from` along `dir` (the sun's and the sky's
/// shadowing both read it), over the rows' union.
fn through(
    vols: &[Vol],
    obs: &[Obs],
    motions: &[Motion],
    from: Vec3,
    dir: Vec3,
    steps: usize,
    t: f32,
) -> f32 {
    let (mut lo, mut hi) = (f32::INFINITY, f32::NEG_INFINITY);
    for v in vols {
        if let Some((a, b)) = slab(v, from, dir) {
            lo = lo.min(a);
            hi = hi.max(b);
        }
    }
    if hi <= lo {
        return 1.0;
    }
    let dt = (hi - lo) / steps as f32;
    let mut tau = 0.0;
    for i in 0..steps {
        let p = from + dir * (lo + (i as f32 + 0.5) * dt);
        for (v, m) in vols.iter().zip(motions) {
            tau += density(v, obs, *m, p, t) * v.sigma;
        }
    }
    (-tau * dt).exp()
}

/// The nearest obstacle box a ray hits and its face normal — the colliders the
/// medium is pushed around, shaded so the displacement reads.
fn obstacle_hit(obs: &[Obs], from: Vec3, dir: Vec3, limit: f32) -> Option<(f32, Vec3)> {
    let mut best = None;
    for o in obs {
        let (mut lo, mut hi) = (f32::NEG_INFINITY, f32::INFINITY);
        let mut normal = Vec3::ZERO;
        let mut hit = true;
        for k in 0..3 {
            let (c, h) = (o.center[k], o.half[k]);
            let (p, d) = (from[k], dir[k]);
            if d.abs() < 1e-7 {
                if p < c - h || p > c + h {
                    hit = false;
                    break;
                }
                continue;
            }
            let mut t1 = (c - h - p) / d;
            let mut t2 = (c + h - p) / d;
            let mut n = Vec3::ZERO;
            if t1 > t2 {
                std::mem::swap(&mut t1, &mut t2);
                n[k] = 1.0;
            } else {
                n[k] = -1.0;
            }
            if t1 > lo {
                lo = t1;
                normal = n;
            }
            hi = hi.min(t2);
        }
        if hit && hi >= lo.max(0.0) && lo >= 0.0 && lo < limit && best.map_or(true, |(b, _)| lo < b)
        {
            best = Some((lo, normal));
        }
    }
    best
}

fn ground(
    vols: &[Vol],
    obs: &[Obs],
    motions: &[Motion],
    light: &Light,
    p: Vec3,
    distance: f32,
    dir: Vec3,
    t: f32,
) -> Vec3 {
    // Detail fades with distance so the horizon does not alias.
    let detail = (1.0 - distance / 24.0).clamp(0.0, 1.0);
    let n = 0.55 * noise(p.x * 2.3, p.z * 2.3)
        + 0.3 * noise(p.x * 9.0, p.z * 9.0)
        + 0.15 * noise(p.x * 37.0, p.z * 37.0);
    let n = 0.5 + (n - 0.5) * detail;
    let albedo = Vec3::new(0.015, 0.018, 0.008).lerp(
        Vec3::new(0.17, 0.12, 0.06),
        ((n - 0.5) * 1.8 + 0.5).clamp(0.0, 1.0),
    );
    let sun = light.sun
        * (light.sun_dir.y * through(vols, obs, motions, p, light.sun_dir, 64, t) / PI);
    let ambient = light.horizon.lerp(light.zenith, 0.5)
        * (0.25 + 0.75 * through(vols, obs, motions, p, Vec3::Y, 24, t));
    let lit = albedo * (sun + ambient);
    let haze = 1.0 - (-distance * 0.035).exp();
    lit.lerp(sky(light, Vec3::new(dir.x, 0.0, dir.z).normalize()), haze)
}

// ---------------------------------------------------------------------------
// The march: the mirror of `neural_fluids_march.wgsl`, over every live row
// ---------------------------------------------------------------------------

/// What a ray brings back, the fluid's parts apart so they can be shown alone.
#[derive(Clone, Copy, Default)]
struct Lit {
    behind: Vec3,
    single: Vec3,
    multiple: Vec3,
    emission: Vec3,
    /// Sky and ground light on the fluid.
    ambient: Vec3,
    transmittance: f32,
}

fn henyey_greenstein(cos: f32, g: f32) -> f32 {
    let d = (1.0 + g * g - 2.0 * g * cos).max(1e-4);
    (1.0 - g * g) / (4.0 * PI * d.powf(1.5))
}

/// The ray's exit through a row's box, in metres.
fn exit_units(v: &Vol, p: Vec3, wi: Vec3) -> f32 {
    let local = (p - (v.center - v.half)) / (2.0 * v.half);
    let d = wi / (2.0 * v.half);
    let mut t = 1e9f32;
    for k in 0..3 {
        if d[k] > 1e-7 {
            t = t.min((1.0 - local[k]) / d[k]);
        } else if d[k] < -1e-7 {
            t = t.min(-local[k] / d[k]);
        }
    }
    if t > 1e8 {
        0.0
    } else {
        t.max(0.0)
    }
}

fn self_transmittance(v: &Vol, p: Vec3, wi: Vec3) -> f32 {
    let reach = exit_units(v, p, wi);
    if reach <= 1e-5 {
        return 1.0;
    }
    let local = (p - (v.center - v.half)) / (2.0 * v.half);
    let step = wi / (2.0 * v.half);
    let seg = reach * 0.25;
    let tau = v.shape.at(local + step * (seg * 0.5), 1)
        + v.shape.at(local + step * (seg * 1.5), 2)
        + v.shape.at(local + step * (seg * 2.5), 2)
        + v.shape.at(local + step * (seg * 3.5), 3);
    (-(tau * v.sigma * seg).min(60.0)).exp()
}

/// The network's twelve inputs at `p`, as the march's `encode_inputs`: the
/// sun's transmittance at four depths, two ambient-occlusion probes, the local
/// extinction, the albedo, the anisotropy, the view angle and the probe's
/// optical thickness.
fn encode_inputs(v: &Vol, p: Vec3, wi: Vec3, rho: f32, cos_phase: f32) -> [f32; 12] {
    let helper = if wi.y.abs() < 0.9 { Vec3::Y } else { Vec3::X };
    let a0 = wi.cross(helper).normalize();
    let a1 = wi.cross(a0).normalize();
    let reach = exit_units(v, p, wi);
    let local = (p - (v.center - v.half)) / (2.0 * v.half);
    let mut f = [0.0; 12];
    for (i, distance) in [0.05f32, 0.2, 0.8, 2.4].into_iter().enumerate() {
        let d = distance.min(reach);
        f[i] = (-v.shape.at(local + wi * (d / (2.0 * v.half)), i) * v.sigma * d).exp();
    }
    for (i, (axis, radius, level)) in [(a0, 0.12, 4), (a1, 0.32, 5)].into_iter().enumerate() {
        let at = |q: Vec3| v.shape.at((q - (v.center - v.half)) / (2.0 * v.half), level);
        let ao = 0.5 * (at(p + axis * radius) + at(p - axis * radius));
        f[4 + i] = (-ao * v.sigma * radius).exp();
    }
    let luma = 0.2126 * v.albedo.x + 0.7152 * v.albedo.y + 0.0722 * v.albedo.z;
    f[6] = (1.0 + rho * v.sigma).ln();
    f[7] = luma;
    f[8] = (1.0 + v.sigma).ln();
    f[9] = v.anisotropy;
    f[10] = cos_phase.clamp(-1.0, 1.0);
    let tau = v.sigma * rho * 0.05;
    f[11] = tau / (1.0 + tau);
    f
}

fn trace(
    vols: &[Vol],
    obs: &[Obs],
    motions: &[Motion],
    weights: &MlpWeights,
    light: &Light,
    eye: Vec3,
    dir: Vec3,
    t: f32,
    jitter: f32,
) -> Lit {
    let to_sun = light.sun_dir;
    let t_ground = (dir.y < -1e-4).then(|| -eye.y / dir.y);
    // The rows' union along the ray, stopped by the ground.
    let (mut lo, mut hi) = (f32::INFINITY, f32::NEG_INFINITY);
    for v in vols {
        if let Some((a, b)) = slab(v, eye, dir) {
            lo = lo.min(a);
            hi = hi.max(b);
        }
    }
    // What lies behind the fluid: a collider's face, else the ground, else the
    // sky. The colliders are drawn wherever the ray reaches them.
    let behind_limit = t_ground.unwrap_or(f32::MAX);
    let behind = match (obstacle_hit(obs, eye, dir, behind_limit), t_ground) {
        (Some((d, n)), _) if d <= behind_limit => {
            let shade =
                Vec3::new(0.055, 0.05, 0.048) * (0.25 + 0.75 * n.dot(to_sun).max(0.0)) * light.sun.max(Vec3::splat(0.35));
            shade
        }
        (_, Some(d)) => ground(vols, obs, motions, light, eye + dir * d, d, dir, t),
        (_, None) => sky(light, dir),
    };
    let mut lit = Lit {
        behind,
        transmittance: 1.0,
        ..Lit::default()
    };
    hi = hi.min(t_ground.unwrap_or(f32::MAX));
    if hi <= lo {
        return lit;
    }
    let dt = (hi - lo) / STEPS as f32;
    let mut since = usize::MAX;
    let mut rho = [0.0f32; MAX_VOLS];
    debug_assert!(vols.len() <= MAX_VOLS);
    for i in 0..STEPS {
        let p = eye + dir * (lo + (i as f32 + jitter) * dt);
        let mut tau = 0.0;
        for (n, (v, m)) in vols.iter().zip(motions).enumerate() {
            rho[n] = density(v, obs, *m, p, t);
            tau += rho[n] * v.sigma;
        }
        since = since.saturating_add(1);
        if tau <= 0.0 {
            continue;
        }
        let keep = (-(tau * dt).min(60.0)).exp();
        let taken = lit.transmittance * (1.0 - keep);
        for (n, v) in vols.iter().enumerate() {
            let r = rho[n];
            if r <= 0.0 {
                continue;
            }
            // This row's share of the step's extinction.
            let taken_v = taken * (r * v.sigma) / tau;
            let phase = henyey_greenstein(dir.dot(to_sun), v.anisotropy);
            lit.single += light.sun
                * (taken_v * v.albedo * phase * self_transmittance(v, p, to_sun));
            let q = warp(*motions.get(n).unwrap_or(&Motion::Still), (p - (v.center - v.half)) / (2.0 * v.half), t);
            lit.emission += v.emission * ((v.emit)(q) * r * v.sigma * dt);
            if since >= 2 && taken_v > 1e-6 {
                let ms = weights.eval_cpu(&encode_inputs(v, p, to_sun, r, to_sun.dot(-dir)));
                let up = through(vols, obs, motions, p, Vec3::Y, 6, t);
                let down = through(vols, obs, motions, p, Vec3::NEG_Y, 4, t);
                lit.multiple += light.sun
                    * (taken_v
                        * (v.albedo * ms[0] * v.ms + v.albedo * v.albedo * ms[1] * v.ms));
                let bounce = Vec3::new(0.20, 0.16, 0.11);
                lit.ambient += (light.horizon.lerp(light.zenith, 0.4) * (0.55 * up)
                    + bounce * (0.5 * down))
                    * (taken_v * v.albedo);
            }
        }
        lit.transmittance *= keep;
        if lit.transmittance < 0.003 {
            break;
        }
    }
    lit
}

// ---------------------------------------------------------------------------
// Frames, the tonemap, the GIF
// ---------------------------------------------------------------------------

/// Filmic tonemap (the ACES fit), then sRGB.
fn tonemap(c: Vec3) -> [u8; 3] {
    let c = c * 0.62;
    let mapped = (c * (c * 2.51 + 0.03)) / (c * (c * 2.43 + 0.59) + 0.14);
    [srgb(mapped.x), srgb(mapped.y), srgb(mapped.z)]
}

fn srgb(linear: f32) -> u8 {
    let v = linear.clamp(0.0, 1.0);
    let s = if v <= 0.003_130_8 {
        12.92 * v
    } else {
        1.055 * v.powf(1.0 / 2.4) - 0.055
    };
    (s * 255.0).round() as u8
}

/// One frame at the loop's phase `t`: every pixel's rays on all cores, averaged
/// and tonemapped into RGB.
fn render_frame(
    vols: &[Vol],
    obs: &[Obs],
    motions: &[Motion],
    weights: &MlpWeights,
    light: &Light,
    t: f32,
) -> Vec<u8> {
    let eye = Vec3::new(1.55, 0.66, 2.45);
    let forward = (Vec3::new(0.5, 0.43, 0.5) - eye).normalize();
    let right = forward.cross(Vec3::Y).normalize();
    let up = right.cross(forward);
    let (w, h) = (WIDTH * SUPERSAMPLE, HEIGHT * SUPERSAMPLE);
    let mut out = vec![Lit::default(); w * h];
    let threads = std::thread::available_parallelism().map_or(4, usize::from);
    std::thread::scope(|scope| {
        for (band, rows) in out.chunks_mut(w * h.div_ceil(threads)).enumerate() {
            scope.spawn(move || {
                for (n, pixel) in rows.iter_mut().enumerate() {
                    let i = band * w * h.div_ceil(threads) + n;
                    let (x, y) = (i % w, i / w);
                    let u = (x as f32 + 0.5) / w as f32 * 2.0 - 1.0;
                    let v = 1.0 - (y as f32 + 0.5) / h as f32 * 2.0;
                    let dir = (forward + right * (u * 0.45) + up * (v * 0.30)).normalize();
                    let jitter = (52.982_918
                        * (0.067_110_56 * x as f32 + 0.005_837_15 * y as f32).fract())
                        .fract();
                    *pixel = trace(vols, obs, motions, weights, light, eye, dir, t, jitter);
                }
            });
        }
    });
    (0..WIDTH * HEIGHT)
        .flat_map(|i| {
            let (x, y) = (i % WIDTH, i / WIDTH);
            let mut sum = [0u32; 3];
            for sy in 0..SUPERSAMPLE {
                for sx in 0..SUPERSAMPLE {
                    let p = &out[(y * SUPERSAMPLE + sy) * w + x * SUPERSAMPLE + sx];
                    let c = tonemap(
                        p.behind * p.transmittance + p.single + p.multiple + p.emission + p.ambient,
                    );
                    for k in 0..3 {
                        sum[k] += u32::from(c[k]);
                    }
                }
            }
            sum.map(|s| (s / (SUPERSAMPLE * SUPERSAMPLE) as u32) as u8)
        })
        .collect()
}

fn write_gif(path: &Path, frames: &[Vec<u8>]) {
    let file = BufWriter::new(std::fs::File::create(path).expect("create gif"));
    let mut encoder = GifEncoder::new(file);
    encoder.set_repeat(Repeat::Infinite).expect("loop forever");
    let delay = Delay::from_numer_denom_ms(DELAY_MS, 1);
    let anim: Vec<AnimFrame> = frames
        .iter()
        .map(|rgb| {
            let rgba: Vec<u8> = rgb
                .chunks_exact(3)
                .flat_map(|p| [p[0], p[1], p[2], 255u8])
                .collect();
            let img = RgbaImage::from_raw(WIDTH as u32, HEIGHT as u32, rgba).expect("image");
            AnimFrame::from_parts(img, 0, 0, delay)
        })
        .collect();
    encoder.encode_frames(anim).expect("encode gif");
}

// ---------------------------------------------------------------------------
// The five situations
// ---------------------------------------------------------------------------

fn no_emit(_: Vec3) -> f32 {
    1.0
}

/// A plume's fire glow, strongest at its base.
fn base_emit(q: Vec3) -> f32 {
    (1.0 - q.y).clamp(0.0, 1.0).powf(2.5)
}

fn main() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let dir = root.join("../docs/images");
    std::fs::create_dir_all(&dir).expect("docs/images");
    let weights =
        MlpWeights::from_bytes(&std::fs::read(root.join("assets/weights.bin")).expect("weights"))
            .expect("parse weights");

    // Dawn fog: one broad, thin medium sloshing under a low warm sun, the
    // shafts reading through it.
    let fog_light = Light {
        sun_dir: Vec3::new(-0.72, 0.34, -0.16).normalize(),
        sun: Vec3::new(9.0, 6.6, 4.6),
        zenith: Vec3::new(0.05, 0.10, 0.28),
        horizon: Vec3::new(0.34, 0.30, 0.36),
    };
    let fog_vols = [Vol {
        shape: Shape::new(VolumeKind::Mist),
        center: Vec3::new(0.5, 0.26, 0.5),
        half: Vec3::new(0.95, 0.34, 0.95),
        sigma: 9.0,
        anisotropy: 0.55,
        albedo: Vec3::new(0.92, 0.92, 0.95),
        ms: 1.0,
        emission: Vec3::ZERO,
        emit: no_emit,
    }];
    let fog: (&str, &Light, &[Vol], &[Obs], &[Motion]) =
        ("sim_fog", &fog_light, &fog_vols, &[], &[Motion::Slosh]);

    // A campfire plume at dusk: sooty density rising on a travelling wave, the
    // fire's glow scattered from the medium's base.
    let smoke_light = Light {
        sun_dir: Vec3::new(-0.40, 0.20, -0.60).normalize(),
        sun: Vec3::new(5.0, 3.2, 2.2),
        zenith: Vec3::new(0.012, 0.020, 0.060),
        horizon: Vec3::new(0.10, 0.08, 0.11),
    };
    let smoke_vols = [Vol {
        shape: Shape::new(VolumeKind::Smoke),
        center: Vec3::new(0.5, 0.55, 0.5),
        half: Vec3::new(0.45, 0.62, 0.45),
        sigma: 16.0,
        anisotropy: 0.35,
        albedo: Vec3::new(0.55, 0.52, 0.50),
        ms: 1.0,
        emission: Vec3::new(2.4, 0.95, 0.25),
        emit: base_emit,
    }];
    let smoke: (&str, &Light, &[Vol], &[Obs], &[Motion]) =
        ("sim_smoke", &smoke_light, &smoke_vols, &[], &[Motion::Rise]);

    // Two fluids mixing: a teal plume and a magenta column sliding toward each
    // other, their albedos interleaving where the boxes overlap.
    let mixing_light = Light {
        sun_dir: Vec3::new(-0.30, 0.55, -0.40).normalize(),
        sun: Vec3::new(2.2, 2.1, 2.4),
        zenith: Vec3::new(0.010, 0.012, 0.022),
        horizon: Vec3::new(0.040, 0.042, 0.060),
    };
    let mixing_vols = [
        Vol {
            shape: Shape::new(VolumeKind::Plume),
            center: Vec3::new(0.30, 0.45, 0.5),
            half: Vec3::new(0.34, 0.52, 0.34),
            sigma: 13.0,
            anisotropy: 0.40,
            albedo: Vec3::new(0.10, 0.62, 0.68),
            ms: 1.0,
            emission: Vec3::ZERO,
            emit: no_emit,
        },
        Vol {
            shape: Shape::new(VolumeKind::Column),
            center: Vec3::new(0.70, 0.45, 0.5),
            half: Vec3::new(0.30, 0.52, 0.30),
            sigma: 13.0,
            anisotropy: 0.40,
            albedo: Vec3::new(0.72, 0.14, 0.58),
            ms: 1.0,
            emission: Vec3::ZERO,
            emit: no_emit,
        },
    ];
    // The pair pushes against itself: the rows slide opposite ways.
    let mixing: (&str, &Light, &[Vol], &[Obs], &[Motion]) = (
        "sim_mixing",
        &mixing_light,
        &mixing_vols,
        &[],
        &[Motion::Push(0.12), Motion::Push(-0.12)],
    );

    // A dense liquid medium: deep blue-green absorption, slow surface waves —
    // the direction high-fi water takes.
    let water_light = Light {
        sun_dir: Vec3::new(-0.35, 0.62, -0.25).normalize(),
        sun: Vec3::new(3.0, 4.4, 5.2),
        zenith: Vec3::new(0.004, 0.020, 0.048),
        horizon: Vec3::new(0.020, 0.050, 0.080),
    };
    let water_vols = [Vol {
        shape: Shape::new(VolumeKind::Blobs),
        center: Vec3::new(0.5, 0.40, 0.5),
        half: Vec3::new(0.88, 0.48, 0.88),
        sigma: 34.0,
        anisotropy: 0.15,
        albedo: Vec3::new(0.10, 0.38, 0.48),
        ms: 1.0,
        emission: Vec3::ZERO,
        emit: no_emit,
    }];
    let water: (&str, &Light, &[Vol], &[Obs], &[Motion]) =
        ("sim_water", &water_light, &water_vols, &[], &[Motion::Waves]);

    // Flow around colliders: the medium drifts past two placed obstacle rows,
    // holding no density inside them (shaded here so the push reads).
    let obstacles_light = Light {
        sun_dir: Vec3::new(-0.45, 0.60, -0.30).normalize(),
        sun: Vec3::new(3.6, 4.2, 3.2),
        zenith: Vec3::new(0.10, 0.12, 0.16),
        horizon: Vec3::new(0.30, 0.33, 0.38),
    };
    let obstacles_vols = [Vol {
        shape: Shape::new(VolumeKind::Clouds),
        center: Vec3::new(0.5, 0.36, 0.5),
        half: Vec3::new(0.95, 0.44, 0.95),
        sigma: 10.0,
        anisotropy: 0.45,
        albedo: Vec3::new(0.90, 0.90, 0.92),
        ms: 1.0,
        emission: Vec3::ZERO,
        emit: no_emit,
    }];
    let obstacles_obs = [
        Obs {
            center: Vec3::new(0.36, 0.32, 0.50),
            half: Vec3::new(0.13, 0.32, 0.13),
            softness: 0.12,
            strength: 1.0,
        },
        Obs {
            center: Vec3::new(0.68, 0.26, 0.42),
            half: Vec3::new(0.10, 0.26, 0.16),
            softness: 0.14,
            strength: 1.0,
        },
    ];
    let obstacles: (&str, &Light, &[Vol], &[Obs], &[Motion]) = (
        "sim_obstacles",
        &obstacles_light,
        &obstacles_vols,
        &obstacles_obs,
        &[Motion::Push(0.10)],
    );

    let situations: [(&str, &Light, &[Vol], &[Obs], &[Motion]); 5] =
        [fog, smoke, mixing, water, obstacles];

    for (name, light, vols, obs, motions) in situations {
        let mut frames = Vec::with_capacity(FRAMES);
        for i in 0..FRAMES {
            let t = i as f32 / FRAMES as f32;
            frames.push(render_frame(vols, obs, motions, &weights, light, t));
            println!("{name}: frame {}/{}", i + 1, FRAMES);
        }
        write_gif(&dir.join(format!("{name}.gif")), &frames);
        println!("{name}: wrote {name}.gif");
    }
}