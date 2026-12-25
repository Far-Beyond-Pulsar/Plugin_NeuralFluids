//! The light the network adds to smoke in the sun, against a path tracer of
//! the same volumes on the CPU. What the network is asked is the march's
//! `encode_inputs`, repeated here.
use glam::Vec3;
use helio_pass_neural_fluids::presets::{generate_volume, VolumeKind};
use helio_pass_neural_fluids::shapes::Shape;
use helio_pass_neural_fluids::weights::{MlpWeights, MLP_INPUTS};

/// Voxels along a shape's side.
const SIDE: usize = 128;
/// View rays a case takes, and the walks from each point one meets.
const RAYS: u32 = 400;
const WALKS: u32 = 4;

/// Uniform numbers in [0, 1), the same every run (xorshift64*).
struct Draws(u64);

impl Draws {
    fn next(&mut self) -> f32 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        (self.0.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 40) as f32 / (1u64 << 24) as f32
    }
}

fn phase(cosine: f32, g: f32) -> f32 {
    (1.0 - g * g) / (4.0 * std::f32::consts::PI * (1.0 + g * g - 2.0 * g * cosine).powf(1.5))
}

/// A direction drawn from the phase function about `dir`.
fn turned(dir: Vec3, g: f32, draws: &mut Draws) -> Vec3 {
    let u = draws.next();
    let cosine = if g == 0.0 {
        1.0 - 2.0 * u
    } else {
        let s = (1.0 - g * g) / (1.0 - g + 2.0 * g * u);
        (1.0 + g * g - s * s) / (2.0 * g)
    };
    let sine = (1.0 - cosine * cosine).max(0.0).sqrt();
    let (x, y) = dir.any_orthonormal_pair();
    let (s, c) = (draws.next() * std::f32::consts::TAU).sin_cos();
    (x * (sine * c) + y * (sine * s) + dir * cosine).normalize()
}

/// A cube of smoke of side 1, `extinction` where it is densest.
struct Smoke<'a> {
    shape: &'a Shape,
    extinction: f32,
    albedo: f32,
    g: f32,
}

impl Smoke<'_> {
    /// The density at `p`, 0 outside the cube: the shader's `shape_at`.
    fn density(&self, p: Vec3, level: usize) -> f32 {
        if p.min_element() < 0.0 || p.max_element() > 1.0 {
            return 0.0;
        }
        let (side, voxels) = (SIDE >> level, &self.shape.mips[level]);
        let at = (p * side as f32 - 0.5).clamp(Vec3::ZERO, Vec3::splat(side as f32 - 1.0));
        let (low, part) = (at.floor(), at.fract());
        let mut sum = 0.0;
        for corner in 0..8 {
            let up = [corner & 1, (corner >> 1) & 1, corner >> 2];
            let mut weight = 1.0;
            let voxel = [2, 1, 0].iter().fold(0, |index, &axis| {
                let share = part[axis];
                weight *= if up[axis] == 1 { share } else { 1.0 - share };
                index * side + (low[axis] as usize + up[axis]).min(side - 1)
            });
            sum += weight * f32::from(voxels[voxel]) / 255.0;
        }
        sum
    }

    /// The optical depth from `p` to the cube's side along `dir`.
    fn depth(&self, p: Vec3, dir: Vec3) -> f32 {
        let length = way_out(p, dir);
        let steps = (length * SIDE as f32).ceil().max(1.0);
        let step = length / steps;
        let densities = (0..steps as u32).map(|i| {
            let along = (i as f32 + 0.5) * step;
            self.density(p + dir * along, 0)
        });
        densities.sum::<f32>() * step * self.extinction
    }

    /// Where a ray from `p` meets the smoke next, if it does.
    fn met(&self, mut p: Vec3, dir: Vec3, draws: &mut Draws) -> Option<Vec3> {
        loop {
            p += dir * (-(1.0 - draws.next()).ln() / self.extinction);
            if p.min_element() < 0.0 || p.max_element() > 1.0 {
                return None;
            }
            if draws.next() < self.density(p, 0) {
                return Some(p);
            }
        }
    }

    /// The light of a sun of 1 that a view ray gets from `from` after more
    /// than one scattering.
    fn traced(&self, from: Vec3, view: Vec3, sun: Vec3, draws: &mut Draws) -> f32 {
        let mut sum = 0.0;
        for _ in 0..WALKS {
            let (mut p, mut dir, mut weight) = (from, view, self.albedo);
            while weight > 1e-3 {
                dir = turned(dir, self.g, draws);
                let Some(next) = self.met(p, dir, draws) else {
                    break;
                };
                p = next;
                weight *= self.albedo;
                sum += weight * phase(dir.dot(sun), self.g) * (-self.depth(p, sun)).exp();
            }
        }
        sum / WALKS as f32
    }

    /// The same as the network has it.
    fn guessed(&self, p: Vec3, view: Vec3, sun: Vec3, weights: &MlpWeights) -> f32 {
        let through = |p: Vec3, level, length: f32| {
            (-self.density(p, level) * self.extinction * length).exp()
        };
        let inside = |p: Vec3| p.clamp(Vec3::ZERO, Vec3::ONE);
        let side = sun.cross(Vec3::Y).normalize();
        let up = sun.cross(side).normalize();
        let around = |way: Vec3, length: f32, level| {
            let [a, b] = [1.0, -1.0].map(|s| self.density(inside(p + way * (s * length)), level));
            (-0.5 * (a + b) * self.extinction * length).exp()
        };
        let mut inputs = [0.0; MLP_INPUTS];
        for (level, length) in [0.05, 0.2, 0.8, 2.4].into_iter().enumerate() {
            let length = f32::min(length, way_out(p, sun));
            inputs[level] = through(p + sun * length, level, length);
        }
        inputs[4] = around(side, 0.12, 4);
        inputs[5] = around(up, 0.32, 5);
        let here = self.density(p, 0) * self.extinction;
        inputs[6] = (1.0 + here).ln();
        inputs[7] = self.albedo;
        inputs[8] = (1.0 + self.extinction).ln();
        inputs[9] = self.g;
        inputs[10] = view.dot(sun);
        inputs[11] = here * 0.05 / (1.0 + here * 0.05);
        let [once, twice] = weights.eval_cpu(&inputs);
        self.albedo * (once + self.albedo * twice)
    }
}

/// How far the cube reaches from `p`, inside it, along `dir`.
fn way_out(p: Vec3, dir: Vec3) -> f32 {
    let to_side = (dir.signum() * 0.5 + 0.5 - p) / dir;
    to_side.min_element().max(0.0)
}

#[test]
fn the_network_adds_the_light_a_path_tracer_finds() {
    let weights = MlpWeights::from_bytes(include_bytes!("../assets/weights.bin")).unwrap();
    let mut draws = Draws(0x9E37_79B9_7F4A_7C15);
    let view = Vec3::new(1e-4, 1e-4, -1.0).normalize();
    // Behind the camera, and ahead of it.
    let suns = [Vec3::new(0.38, 0.64, 0.66), Vec3::new(0.38, 0.64, -0.66)];
    let mut squares = 0.0;
    let mut count = 0.0;
    for kind in [VolumeKind::Plume, VolumeKind::Clouds, VolumeKind::Blobs] {
        let shape = Shape::from_volume(&generate_volume(kind, 1, SIDE as u32));
        for (extinction, albedo, g) in [
            (8.0, 0.9, 0.4),
            (8.0, 0.3, 0.4),
            (2.0, 0.9, 0.4),
            (24.0, 0.95, 0.0),
        ] {
            let smoke = Smoke {
                shape: &shape,
                extinction,
                albedo,
                g,
            };
            for sun in suns.map(Vec3::normalize) {
                let [mut once, mut traced, mut guessed] = [0.0; 3];
                for _ in 0..RAYS {
                    let from = Vec3::new(draws.next(), draws.next(), 1.0);
                    let Some(p) = smoke.met(from, view, &mut draws) else {
                        continue;
                    };
                    once += albedo * phase(view.dot(sun), g) * (-smoke.depth(p, sun)).exp();
                    traced += smoke.traced(p, view, sun, &mut draws);
                    guessed += smoke.guessed(p, view, sun, &weights);
                }
                let ratio = (once + guessed) / (once + traced);
                println!(
                    "{kind:?}, {extinction} across, albedo {albedo}, g {g}, sun {}: {ratio:.2} of \
                     the traced, {:.2} of it scattered once",
                    if sun.z > 0.0 { "behind" } else { "ahead" },
                    once / (once + traced)
                );
                assert!((0.6..1.5).contains(&ratio), "{ratio}");
                squares += ratio.ln().powi(2);
                count += 1.0;
            }
        }
    }
    let typical = f32::exp((squares / count).sqrt());
    println!("typically off by {typical}");
    assert!(typical < 1.15);
}
