//! Draws the README's images into `docs/images/` from the plugin's own preset
//! generators and network weights:
//!
//! ```text
//! cargo run --release -p helio-pass-neural-fluids --example readme_charts
//! ```
//!
//! The fog previews are a CPU mirror of `shaders/neural_fluids_march.wgsl` for one
//! cube and one sun, in a small made-up scene. They are not frames from the
//! engine.

use std::f32::consts::PI;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};

use glam::Vec3;
use helio_pass_neural_fluids::presets::{generate_volume, VolumeKind};
use helio_pass_neural_fluids::volume::{build_mip_bytes, MipMode};
use helio_pass_neural_fluids::weights::MlpWeights;

const SIDE: usize = 128;
const SIZE: usize = 320;
const STEPS: usize = 192;
/// Extinction per unit of the box's side: density 1.4 /m in a 10 m box.
const SIGMA_T: f32 = 14.0;
const ALBEDO: f32 = 0.9;
const ANISOTROPY: f32 = 0.4;
const EDGE_FADE: f32 = 0.1;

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

fn exit_units(p: Vec3, d: Vec3) -> f32 {
    let mut t = 1e9f32;
    for i in 0..3 {
        if d[i] > 1e-7 {
            t = t.min((1.0 - p[i]) / d[i]);
        } else if d[i] < -1e-7 {
            t = t.min(-p[i] / d[i]);
        }
    }
    if t > 1e8 {
        0.0
    } else {
        t.max(0.0)
    }
}

fn self_transmittance(shape: &Shape, p: Vec3, wi: Vec3) -> f32 {
    let reach = exit_units(p, wi);
    if reach <= 1e-5 {
        return 1.0;
    }
    let seg = reach * 0.25;
    let tau = shape.at(p + wi * (seg * 0.5), 1)
        + shape.at(p + wi * (seg * 1.5), 2)
        + shape.at(p + wi * (seg * 2.5), 2)
        + shape.at(p + wi * (seg * 3.5), 3);
    (-(tau * SIGMA_T * seg).min(60.0)).exp()
}

fn encode_inputs(shape: &Shape, p: Vec3, wi: Vec3, rho: f32, cos_phase: f32) -> [f32; 12] {
    let helper = if wi.y.abs() < 0.9 { Vec3::Y } else { Vec3::X };
    let a0 = wi.cross(helper).normalize();
    let a1 = wi.cross(a0).normalize();
    let reach = exit_units(p, wi);
    let mut f = [0.0; 12];
    for (i, distance) in [0.05f32, 0.2, 0.8, 2.4].into_iter().enumerate() {
        let d = distance.min(reach);
        f[i] = (-shape.at(p + wi * d, i) * SIGMA_T * d).exp();
    }
    for (i, (axis, radius, level)) in [(a0, 0.12, 4), (a1, 0.32, 5)].into_iter().enumerate() {
        let at = |q: Vec3| shape.at(q.clamp(Vec3::ZERO, Vec3::ONE), level);
        let ao = 0.5 * (at(p + axis * radius) + at(p - axis * radius));
        f[4 + i] = (-ao * SIGMA_T * radius).exp();
    }
    f[6] = (1.0 + rho * SIGMA_T).ln();
    f[7] = ALBEDO;
    f[8] = (1.0 + SIGMA_T).ln();
    f[9] = ANISOTROPY;
    f[10] = cos_phase.clamp(-1.0, 1.0);
    let tau = SIGMA_T * rho * 0.05;
    f[11] = tau / (1.0 + tau);
    f
}

fn henyey_greenstein(cos: f32, g: f32) -> f32 {
    let d = (1.0 + g * g - 2.0 * g * cos).max(1e-4);
    (1.0 - g * g) / (4.0 * PI * d.powf(1.5))
}

// ── The preview scene ────────────────────────────────────────────────────────
//
// The box is [0, 1]^3 resting on a ground plane at y = 0, under a sky with one
// sun. The plugin lights fog with the sun alone; the sky and ground light on
// the fog (`Lit::ambient`) exists only in these previews, to set the shapes in
// an environment.

const WIDTH: usize = 600;
const HEIGHT: usize = 400;
/// Rays along each side of a pixel.
const SUPERSAMPLE: usize = 2;

fn to_sun() -> Vec3 {
    Vec3::new(-0.62, 0.72, -0.12).normalize()
}

const SUN: Vec3 = Vec3::new(10.0, 8.6, 6.8);
const ZENITH: Vec3 = Vec3::new(0.025, 0.085, 0.30);
const HORIZON: Vec3 = Vec3::new(0.26, 0.38, 0.58);

fn sky(dir: Vec3) -> Vec3 {
    let up = dir.y.max(0.0);
    let base = HORIZON.lerp(ZENITH, up.powf(0.55));
    let toward = dir.dot(to_sun()).max(0.0);
    base + SUN * (0.012 * toward.powf(8.0) + 0.05 * toward.powf(256.0))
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
    let b = hash(ix, iz + 1) + (hash(ix + 1, iz + 1) - hash(ix, iz + 1)) * u;
    a + (b - a) * v
}

/// What the volume lets through from `from` along `dir`.
fn through(shape: &Shape, from: Vec3, dir: Vec3, steps: usize) -> f32 {
    let t1 = (Vec3::ZERO - from) / dir;
    let t2 = (Vec3::ONE - from) / dir;
    let lo = t1.min(t2).max_element().max(0.0);
    let hi = t1.max(t2).min_element();
    if hi <= lo {
        return 1.0;
    }
    let dt = (hi - lo) / steps as f32;
    let tau: f32 = (0..steps)
        .map(|i| shape.at(from + dir * (lo + (i as f32 + 0.5) * dt), 0))
        .sum();
    (-tau * SIGMA_T * dt).exp()
}

fn ground(shape: &Shape, p: Vec3, distance: f32, dir: Vec3) -> Vec3 {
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
    let sun = SUN * (to_sun().y * through(shape, p, to_sun(), 64) / PI);
    let ambient = HORIZON.lerp(ZENITH, 0.5) * (0.25 + 0.75 * through(shape, p, Vec3::Y, 24));
    let lit = albedo * (sun + ambient);
    let haze = 1.0 - (-distance * 0.035).exp();
    lit.lerp(sky(Vec3::new(dir.x, 0.0, dir.z).normalize()), haze)
}

/// What a ray brings back, the fog's parts apart so they can be shown alone.
#[derive(Clone, Copy, Default)]
struct Lit {
    behind: Vec3,
    single: Vec3,
    multiple: Vec3,
    /// Sky and ground light on the fog: previews only.
    ambient: Vec3,
    transmittance: f32,
}

fn trace(shape: &Shape, weights: &MlpWeights, eye: Vec3, dir: Vec3, jitter: f32) -> Lit {
    let to_sun = to_sun();
    let t_ground = (dir.y < -1e-4).then(|| -eye.y / dir.y);
    let mut lit = Lit {
        behind: match t_ground {
            Some(t) => ground(shape, eye + dir * t, t, dir),
            None => sky(dir),
        },
        transmittance: 1.0,
        ..Lit::default()
    };
    let t1 = (Vec3::ZERO - eye) / dir;
    let t2 = (Vec3::ONE - eye) / dir;
    let lo = t1.min(t2).max_element().max(0.0);
    let hi = t1.max(t2).min_element().min(t_ground.unwrap_or(f32::MAX));
    if hi <= lo {
        return lit;
    }
    let dt = (hi - lo) / STEPS as f32;
    let phase = henyey_greenstein(dir.dot(to_sun), ANISOTROPY);
    let (mut ms, mut up, mut down) = ([0.0f32; 2], 1.0, 1.0);
    let mut since = usize::MAX;
    for i in 0..STEPS {
        let p = eye + dir * (lo + (i as f32 + jitter) * dt);
        let inside = Vec3::ONE - (p * 2.0 - 1.0).abs();
        let edge = (inside.min_element() / EDGE_FADE).clamp(0.0, 1.0);
        let rho = shape.at(p, 0) * edge * edge * (3.0 - 2.0 * edge);
        since = since.saturating_add(1);
        if rho <= 0.0 {
            continue;
        }
        let keep = (-(rho * SIGMA_T * dt).min(60.0)).exp();
        let taken = lit.transmittance * (1.0 - keep);
        lit.single += SUN * (taken * ALBEDO * phase * self_transmittance(shape, p, to_sun));
        if taken > 1e-6 {
            if since >= 2 {
                ms = weights.eval_cpu(&encode_inputs(shape, p, to_sun, rho, to_sun.dot(-dir)));
                up = through(shape, p, Vec3::Y, 6);
                down = through(shape, p, Vec3::NEG_Y, 4);
                since = 0;
            }
            lit.multiple += SUN * (taken * (ALBEDO * ms[0] + ALBEDO * ALBEDO * ms[1]));
            let bounce = Vec3::new(0.20, 0.16, 0.11);
            lit.ambient += (HORIZON.lerp(ZENITH, 0.4) * (0.55 * up) + bounce * (0.5 * down))
                * (taken * ALBEDO);
        }
        lit.transmittance *= keep;
        if lit.transmittance < 0.003 {
            break;
        }
    }
    lit
}

/// The scene at `SUPERSAMPLE` rays a pixel side, row by row, on all cores.
fn render(shape: &Shape, weights: &MlpWeights) -> Vec<Lit> {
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
                    *pixel = trace(shape, weights, eye, dir, jitter);
                }
            });
        }
    });
    out
}

/// Filmic tonemap (the ACES fit), then sRGB.
fn tonemap(c: Vec3) -> [u8; 3] {
    let c = c * 0.62;
    let mapped = (c * (c * 2.51 + 0.03)) / (c * (c * 2.43 + 0.59) + 0.14);
    [srgb(mapped.x), srgb(mapped.y), srgb(mapped.z)]
}

/// Averages each pixel's rays, tonemapped, into an image.
fn resolve(rays: &[Lit], colour: impl Fn(&Lit) -> Vec3) -> Vec<u8> {
    let w = WIDTH * SUPERSAMPLE;
    (0..WIDTH * HEIGHT)
        .flat_map(|i| {
            let (x, y) = (i % WIDTH, i / WIDTH);
            let mut sum = [0u32; 3];
            for sy in 0..SUPERSAMPLE {
                for sx in 0..SUPERSAMPLE {
                    let c = tonemap(colour(
                        &rays[(y * SUPERSAMPLE + sy) * w + x * SUPERSAMPLE + sx],
                    ));
                    for k in 0..3 {
                        sum[k] += u32::from(c[k]);
                    }
                }
            }
            sum.map(|s| (s / (SUPERSAMPLE * SUPERSAMPLE) as u32) as u8)
        })
        .collect()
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

fn write_png(path: &Path, width: usize, height: usize, rgb: &[u8]) {
    let file = std::io::BufWriter::new(std::fs::File::create(path).expect("create png"));
    let mut encoder = png::Encoder::new(file, width as u32, height as u32);
    encoder.set_color(png::ColorType::Rgb);
    encoder.set_depth(png::BitDepth::Eight);
    encoder
        .write_header()
        .and_then(|mut w| w.write_image_data(rgb))
        .expect("write png");
}

/// The middle slice of the shape, white (empty) to deep blue (densest).
fn slice_png(path: &Path, shape: &Shape) {
    let rgb: Vec<u8> = (0..SIZE * SIZE)
        .flat_map(|i| {
            let p = Vec3::new(
                (i % SIZE) as f32 / SIZE as f32,
                1.0 - (i / SIZE) as f32 / SIZE as f32,
                0.5,
            );
            let d = shape.at(p, 0);
            let (light, dark) = ([246.0, 248.0, 252.0], [10.0, 45.0, 100.0]);
            [0, 1, 2].map(|c| (light[c] + (dark[c] - light[c]) * d) as u8)
        })
        .collect();
    write_png(path, SIZE, SIZE, &rgb);
}

// ── SVG ──────────────────────────────────────────────────────────────────────

const INK: &str = "#191919";
const MUTED: &str = "#666666";
const GRID: &str = "#e6e6e6";
const SERIES: [&str; 3] = ["#257de0", "#f47230", "#00b894"];

fn svg_open(width: u32, height: u32, title: &str, subtitle: &str) -> String {
    format!(
        "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"{width}\" height=\"{height}\" viewBox=\"0 0 {width} {height}\" font-family=\"system-ui, -apple-system, Segoe UI, sans-serif\" font-size=\"12\">\n<rect width=\"100%\" height=\"100%\" fill=\"#ffffff\"/>\n<text x=\"16\" y=\"24\" font-size=\"15\" font-weight=\"600\" fill=\"{INK}\">{title}</text>\n<text x=\"16\" y=\"43\" fill=\"{MUTED}\">{subtitle}</text>\n"
    )
}

fn text(svg: &mut String, x: f32, y: f32, anchor: &str, fill: &str, body: &str) {
    let _ = writeln!(
        svg,
        "<text x=\"{x:.1}\" y=\"{y:.1}\" text-anchor=\"{anchor}\" fill=\"{fill}\">{body}</text>"
    );
}

fn line(svg: &mut String, x1: f32, y1: f32, x2: f32, y2: f32, stroke: &str, width: f32) {
    let _ = writeln!(svg, "<line x1=\"{x1:.1}\" y1=\"{y1:.1}\" x2=\"{x2:.1}\" y2=\"{y2:.1}\" stroke=\"{stroke}\" stroke-width=\"{width}\"/>");
}

struct Series {
    name: &'static str,
    /// (x in 0..1 of the axis, value).
    points: Vec<(f32, f32)>,
}

/// A line chart with a legend; `ticks` are (position 0..1, label).
fn line_chart(
    path: &Path,
    title: &str,
    subtitle: &str,
    x_label: &str,
    ticks: &[(f32, String)],
    series: &[Series],
) {
    let (w, h) = (720.0f32, 380.0f32);
    let (left, right, top, bottom) = (64.0, 20.0, 88.0, 52.0);
    let peak = series
        .iter()
        .flat_map(|s| s.points.iter().map(|p| p.1))
        .fold(0.0f32, f32::max);
    let magnitude = 10f32.powf(peak.log10().floor());
    let step = [0.2, 0.5, 1.0, 2.0]
        .map(|m| m * magnitude)
        .into_iter()
        .find(|s| peak / s <= 5.0)
        .unwrap_or(peak);
    let max = (peak / step).ceil() * step;
    let px = |x: f32| left + x * (w - left - right);
    let py = |y: f32| h - bottom - y / max * (h - top - bottom);
    let mut svg = svg_open(w as u32, h as u32, title, subtitle);
    for i in 0..=(max / step).round() as u32 {
        let value = i as f32 * step;
        line(&mut svg, left, py(value), w - right, py(value), GRID, 1.0);
        text(
            &mut svg,
            left - 8.0,
            py(value) + 4.0,
            "end",
            MUTED,
            &format!("{value:.3}"),
        );
    }
    for (x, label) in ticks {
        text(&mut svg, px(*x), h - bottom + 18.0, "middle", MUTED, label);
    }
    text(
        &mut svg,
        (left + w - right) / 2.0,
        h - 12.0,
        "middle",
        MUTED,
        x_label,
    );
    for (i, s) in series.iter().enumerate() {
        let points: Vec<String> = s
            .points
            .iter()
            .map(|(x, y)| format!("{:.1},{:.1}", px(*x), py(*y)))
            .collect();
        let _ = writeln!(
            svg,
            "<polyline fill=\"none\" stroke=\"{}\" stroke-width=\"2\" points=\"{}\"/>",
            SERIES[i],
            points.join(" ")
        );
        let x = 16.0 + i as f32 * 210.0;
        line(&mut svg, x, 64.0, x + 18.0, 64.0, SERIES[i], 3.0);
        text(&mut svg, x + 24.0, 68.0, "start", INK, s.name);
    }
    svg.push_str("</svg>\n");
    std::fs::write(path, svg).expect("write svg");
}

/// Horizontal bars with their values written at the end; `groups` are
/// (label, value, fill).
fn bar_chart(path: &Path, title: &str, subtitle: &str, bars: &[(String, f32, &str)], unit: &str) {
    let (w, row, left, top) = (720.0f32, 26.0f32, 190.0f32, 62.0f32);
    let h = top + bars.len() as f32 * row + 16.0;
    let max = bars.iter().map(|b| b.1).fold(0.0f32, f32::max);
    let mut svg = svg_open(w as u32, h as u32, title, subtitle);
    for (i, (label, value, fill)) in bars.iter().enumerate() {
        let y = top + i as f32 * row;
        let length = (value / max * (w - left - 90.0)).max(4.0);
        text(&mut svg, left - 10.0, y + 14.0, "end", INK, label);
        // Square at the baseline, rounded at the data end.
        let _ = writeln!(
            svg,
            "<path fill=\"{fill}\" d=\"M{left} {y}h{:.1}a4 4 0 0 1 4 4v10a4 4 0 0 1 -4 4h-{:.1}z\"/>",
            length - 4.0,
            length - 4.0
        );
        let shown = if *value < 10.0 {
            format!("{value:.1}{unit}")
        } else {
            format!("{value:.0}{unit}")
        };
        text(
            &mut svg,
            left + length + 8.0,
            y + 14.0,
            "start",
            MUTED,
            &shown,
        );
    }
    line(&mut svg, left, top - 6.0, left, h - 12.0, "#999999", 1.0);
    svg.push_str("</svg>\n");
    std::fs::write(path, svg).expect("write svg");
}

/// The network's inputs deep inside a uniform fog of extinction `sigma`
/// (per unit of the box's side), lit from half a unit away.
fn uniform_inputs(sigma: f32, cos_phase: f32, g: f32) -> [f32; 12] {
    let t = |d: f32| (-sigma * d).exp();
    let tau = sigma * 0.05;
    [
        t(0.05),
        t(0.2),
        t(0.5),
        t(0.5),
        t(0.12),
        t(0.32),
        (1.0 + sigma).ln(),
        ALBEDO,
        (1.0 + sigma).ln(),
        g,
        cos_phase,
        tau / (1.0 + tau),
    ]
}

fn network_charts(dir: &Path, weights: &MlpWeights) {
    let (low, high) = (0.05f32, 100.0f32);
    let sigma = |x: f32| low * (high / low).powf(x);
    let at = |s: f32| (s / low).ln() / (high / low).ln();
    let curve = |output: usize| {
        (0..=120)
            .map(|i| {
                let x = i as f32 / 120.0;
                (
                    x,
                    weights.eval_cpu(&uniform_inputs(sigma(x), 0.0, ANISOTROPY))[output],
                )
            })
            .collect()
    };
    let ticks: Vec<_> = [0.05f32, 0.2, 1.0, 5.0, 20.0, 100.0]
        .map(|s| (at(s), s.to_string()))
        .into();
    line_chart(
        &dir.join("network_extinction.svg"),
        "Network outputs against extinction",
        "Uniform fog, albedo 0.9, g 0.4, view at 90 degrees to the sun. Light = w1·albedo + w2·albedo²",
        "Extinction per box side (log scale)",
        &ticks,
        &[
            Series { name: "w1", points: curve(0) },
            Series { name: "w2", points: curve(1) },
        ],
    );

    let angle = |g: f32| {
        (0..=90)
            .map(|i| {
                let x = i as f32 / 90.0;
                let cos = (x * PI).cos();
                let [w1, w2] = weights.eval_cpu(&uniform_inputs(SIGMA_T, cos, g));
                (x, ALBEDO * w1 + ALBEDO * ALBEDO * w2)
            })
            .collect()
    };
    let ticks: Vec<_> = [0, 45, 90, 135, 180]
        .map(|d| (d as f32 / 180.0, format!("{d}°")))
        .into();
    line_chart(
        &dir.join("network_angle.svg"),
        "Multiple scattering against view angle",
        "Network's scattered light per unit sun radiance. Uniform fog, extinction 6, albedo 0.9",
        "Angle between the network's two directions, wi and wo",
        &ticks,
        &[
            Series {
                name: "g = 0 (isotropic)",
                points: angle(0.0),
            },
            Series {
                name: "g = 0.4 (default)",
                points: angle(0.4),
            },
            Series {
                name: "g = 0.8 (forward)",
                points: angle(0.8),
            },
        ],
    );
}

fn cost_chart(dir: &Path) {
    let mut bars = Vec::new();
    for steps in [32u32, 64, 96, 128] {
        for (rate, fill) in [(1u32, "#0d4a8f"), (2, "#257de0"), (4, "#86b9f0")] {
            // Per step inside fog: 1 density, 4 toward the sun, 8 network probes.
            let samples = steps * 5 + steps.div_ceil(rate) * 8;
            let rate = if rate == 1 {
                "every step".into()
            } else {
                format!("every {rate}{}", if rate == 2 { "nd" } else { "th" })
            };
            bars.push((format!("{steps} steps, {rate}"), samples as f32, fill));
        }
    }
    bar_chart(
        &dir.join("cost_samples.svg"),
        "Worst-case density samples per ray, per volume",
        "Counted from the shader for the sun; lamps and shadow maps are extra. Not a timing",
        &bars,
        "",
    );
}

fn main() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let dir = root.join("../docs/images");
    std::fs::create_dir_all(&dir).expect("docs/images");
    let weights =
        MlpWeights::from_bytes(&std::fs::read(root.join("assets/weights.bin")).expect("weights"))
            .expect("parse weights");

    network_charts(&dir, &weights);
    cost_chart(&dir);

    let mut share = Vec::new();
    for kind in VolumeKind::ALL {
        let name = format!("{kind:?}").to_lowercase();
        let shape = Shape::new(kind);
        slice_png(&dir.join(format!("slice_{name}.png")), &shape);
        let rays = render(&shape, &weights);
        let preview = resolve(&rays, |p| {
            p.behind * p.transmittance + p.single + p.multiple + p.ambient
        });
        write_png(
            &dir.join(format!("preview_{name}.png")),
            WIDTH,
            HEIGHT,
            &preview,
        );
        let (single, multiple) = rays.iter().fold((0.0f64, 0.0f64), |a, p| {
            (a.0 + f64::from(p.single.x), a.1 + f64::from(p.multiple.x))
        });
        let percent = (100.0 * multiple / (single + multiple)) as f32;
        println!("{kind:?}: network share {percent:.2}%");
        share.push((format!("{kind:?}"), percent, SERIES[0]));
        if matches!(kind, VolumeKind::Blobs | VolumeKind::Clouds) {
            // Side by side, the plugin's own lighting only: sun single
            // scattering, then with the network, then the network alone x4.
            let panels = [
                resolve(&rays, |p| p.behind * p.transmittance + p.single),
                resolve(&rays, |p| {
                    p.behind * p.transmittance + p.single + p.multiple
                }),
                resolve(&rays, |p| p.multiple * 4.0),
            ];
            let gap = 8;
            let width = WIDTH * 3 + gap * 2;
            let mut rgb = vec![255u8; width * HEIGHT * 3];
            for (n, panel) in panels.iter().enumerate() {
                for y in 0..HEIGHT {
                    let at = 3 * (y * width + n * (WIDTH + gap));
                    rgb[at..at + 3 * WIDTH]
                        .copy_from_slice(&panel[3 * y * WIDTH..3 * (y + 1) * WIDTH]);
                }
            }
            write_png(
                &dir.join(format!("compare_{name}.png")),
                width,
                HEIGHT,
                &rgb,
            );
        }
    }
    bar_chart(
        &dir.join("network_share.svg"),
        "How much of the scattered light the network adds",
        "Share of all in-scattered light in each preview image (seed 1, extinction 14 per box side, albedo 0.9)",
        &share,
        "%",
    );
}
