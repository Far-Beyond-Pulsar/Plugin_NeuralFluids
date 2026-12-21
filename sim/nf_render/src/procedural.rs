//! CPU generators for test scenes: noise densities, particle lumps, splash patterns.

pub struct Rng(pub u64);
impl Rng {
    pub fn next_u32(&mut self) -> u32 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (self.0 >> 33) as u32
    }
    /// Uniform in [0, 1).
    pub fn f32(&mut self) -> f32 {
        self.next_u32() as f32 / (1u64 << 31) as f32
    }
    pub fn range(&mut self, a: f32, b: f32) -> f32 {
        a + (b - a) * self.f32()
    }
}

fn hash3(x: i32, y: i32, z: i32, seed: u32) -> f32 {
    let mut h = (x as u32).wrapping_mul(0x8da6b343) ^ (y as u32).wrapping_mul(0xd8163841) ^ (z as u32).wrapping_mul(0xcb1ab31f) ^ seed.wrapping_mul(0x9e3779b1);
    h ^= h >> 16;
    h = h.wrapping_mul(0x7feb352d);
    h ^= h >> 15;
    h = h.wrapping_mul(0x846ca68b);
    h ^= h >> 16;
    (h & 0xffffff) as f32 / 16777216.0
}

/// Smooth value noise in [0, 1].
pub fn value_noise(p: [f32; 3], seed: u32) -> f32 {
    let (ix, iy, iz) = (p[0].floor(), p[1].floor(), p[2].floor());
    let (fx, fy, fz) = (p[0] - ix, p[1] - iy, p[2] - iz);
    let s = |t: f32| t * t * (3.0 - 2.0 * t);
    let (ux, uy, uz) = (s(fx), s(fy), s(fz));
    let (x, y, z) = (ix as i32, iy as i32, iz as i32);
    let h = |dx, dy, dz| hash3(x + dx, y + dy, z + dz, seed);
    let l = |a: f32, b: f32, t: f32| a + (b - a) * t;
    let x00 = l(h(0, 0, 0), h(1, 0, 0), ux);
    let x10 = l(h(0, 1, 0), h(1, 1, 0), ux);
    let x01 = l(h(0, 0, 1), h(1, 0, 1), ux);
    let x11 = l(h(0, 1, 1), h(1, 1, 1), ux);
    l(l(x00, x10, uy), l(x01, x11, uy), uz)
}

pub fn fbm(p: [f32; 3], octaves: u32, seed: u32) -> f32 {
    let (mut a, mut f, mut sum, mut norm) = (0.5, 1.0, 0.0, 0.0);
    for o in 0..octaves {
        sum += a * value_noise([p[0] * f, p[1] * f, p[2] * f], seed + o);
        norm += a;
        a *= 0.5;
        f *= 2.03;
    }
    sum / norm
}

/// Extinction (1/m) of a rising plume: a column that widens and gets turbulent with height,
/// carved by fbm noise. y up; `peak` is the maximum extinction.
pub fn plume(dims: [u32; 3], peak: f32, seed: u32) -> Vec<f32> {
    let [nx, ny, nz] = dims;
    let mut v = vec![0.0f32; (nx * ny * nz) as usize];
    for z in 0..nz {
        for y in 0..ny {
            for x in 0..nx {
                let (u, w, t) = ((x as f32 + 0.5) / nx as f32 - 0.5, (z as f32 + 0.5) / nz as f32 - 0.5, (y as f32 + 0.5) / ny as f32);
                let ax = 0.06 * (t * 9.0 + seed as f32).sin() * t;
                let az = 0.06 * (t * 7.0 + 2.0 * seed as f32).cos() * t;
                let r = ((u - ax).powi(2) + (w - az).powi(2)).sqrt();
                let radius = 0.07 + 0.2 * t.powf(0.8);
                let warp = fbm([u * 9.0 + 3.0, t * 2.0, w * 9.0 + 1.0], 5, seed);
                let warp2 = fbm([u * 22.0, t * 18.0, w * 22.0], 3, seed + 11);
                let shape = 1.0 - (r / radius).powi(2) * (0.55 + 0.9 * warp);
                let n1 = fbm([u * 14.0, t * 12.0, w * 14.0], 5, seed + 3);
                let d = ((shape - 0.30 + 0.7 * (warp - 0.5) + 0.9 * (warp2 - 0.5) + 0.5 * (n1 - 0.5)) * 2.2).clamp(0.0, 1.0);
                let d = d * d * (3.0 - 2.0 * d);
                let fade = (t / 0.08).min(1.0) * (1.0 - ((t - 0.8) / 0.2).clamp(0.0, 1.0));
                v[(x + nx * (y + ny * z)) as usize] = peak * d * fade;
            }
        }
    }
    v
}

/// A uniform-extinction ball; each cell holds the covered fraction (4^3 subsamples) times sigma.
pub fn ball_coverage(dims: [u32; 3], dx: f32, origin: [f32; 3], centre: [f32; 3], radius: f32, sigma: f32) -> Vec<f32> {
    let [nx, ny, nz] = dims;
    let mut v = vec![0.0f32; (nx * ny * nz) as usize];
    for z in 0..nz {
        for y in 0..ny {
            for x in 0..nx {
                let mut c = 0;
                for k in 0..64 {
                    let (i, j, l) = (k & 3, (k >> 2) & 3, k >> 4);
                    let p = [
                        origin[0] + (x as f32 + (i as f32 + 0.5) / 4.0) * dx,
                        origin[1] + (y as f32 + (j as f32 + 0.5) / 4.0) * dx,
                        origin[2] + (z as f32 + (l as f32 + 0.5) / 4.0) * dx,
                    ];
                    let d = [p[0] - centre[0], p[1] - centre[1], p[2] - centre[2]];
                    if d[0] * d[0] + d[1] * d[1] + d[2] * d[2] < radius * radius {
                        c += 1;
                    }
                }
                v[(x + nx * (y + ny * z)) as usize] = sigma * c as f32 / 64.0;
            }
        }
    }
    v
}

/// Billowy smoke ball filling the grid.
pub fn smoke_ball(dims: [u32; 3], peak: f32, seed: u32) -> Vec<f32> {
    let [nx, ny, nz] = dims;
    let mut v = vec![0.0f32; (nx * ny * nz) as usize];
    for z in 0..nz {
        for y in 0..ny {
            for x in 0..nx {
                let p = [(x as f32 + 0.5) / nx as f32 - 0.5, (y as f32 + 0.5) / ny as f32 - 0.5, (z as f32 + 0.5) / nz as f32 - 0.5];
                let r = (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt() * 2.0;
                let n = fbm([p[0] * 8.0 + 7.0, p[1] * 8.0, p[2] * 8.0], 5, seed);
                let n2 = fbm([p[0] * 24.0, p[1] * 24.0 + 3.0, p[2] * 24.0], 3, seed + 5);
                let d = ((0.92 - r) * 1.6 + 1.1 * (n - 0.5) + 0.4 * (n2 - 0.5)).clamp(0.0, 1.0);
                v[(x + nx * (y + ny * z)) as usize] = peak * d * d;
            }
        }
    }
    v
}

/// Particles on a cubic lattice inside a predicate region (returns the species for kept points).
pub fn lattice_particles(min: [f32; 3], max: [f32; 3], spacing: f32, inside: impl Fn([f32; 3]) -> Option<f32>) -> Vec<[f32; 4]> {
    let mut out = Vec::new();
    let n = [0, 1, 2].map(|i| ((max[i] - min[i]) / spacing).floor() as i32);
    for z in 0..=n[2] {
        for y in 0..=n[1] {
            for x in 0..=n[0] {
                let p = [min[0] + x as f32 * spacing, min[1] + y as f32 * spacing, min[2] + z as f32 * spacing];
                if let Some(s) = inside(p) {
                    out.push([p[0], p[1], p[2], s]);
                }
            }
        }
    }
    out
}

/// A splash: a pool with a crater and rim, a crown of droplets on ballistic arcs, loose droplets.
pub fn splash(spacing: f32, seed: u64) -> Vec<[f32; 4]> {
    let mut rng = Rng(seed);
    let mut out = Vec::new();
    let r_pool = 0.9f32;
    let depth = 0.25f32;
    let n = (2.0 * r_pool / spacing) as i32;
    for z in 0..=n {
        for x in 0..=n {
            let px = -r_pool + x as f32 * spacing;
            let pz = -r_pool + z as f32 * spacing;
            let r = (px * px + pz * pz).sqrt();
            if r > r_pool {
                continue;
            }
            let rim = 0.16 * (-((r - 0.32) / 0.1).powi(2)).exp() - 0.12 * (-(r / 0.18).powi(2)).exp();
            let top = depth + rim;
            let mut y = 0.0;
            while y < top {
                out.push([px, y + spacing * 0.5, pz, 0.0]);
                y += spacing;
            }
        }
    }
    for k in 0..28 {
        let a = k as f32 / 28.0 * std::f32::consts::TAU + rng.range(-0.1, 0.1);
        let speed = rng.range(1.6, 2.6);
        let up = rng.range(2.0, 3.0);
        let beads = rng.range(4.0, 9.0) as i32;
        for b in 0..beads {
            let t = 0.05 + b as f32 * 0.035 + rng.range(0.0, 0.015);
            let (dx, dz) = (a.cos(), a.sin());
            let pr = 0.3 + speed * t * 0.35;
            let py = depth + 0.1 + up * t - 4.9 * t * t;
            if py > 0.05 {
                out.push([dx * pr + rng.range(-0.01, 0.01), py, dz * pr + rng.range(-0.01, 0.01), 0.0]);
            }
        }
    }
    for _ in 0..70 {
        let a = rng.range(0.0, std::f32::consts::TAU);
        let pr = rng.range(0.05, 0.6);
        out.push([a.cos() * pr, rng.range(0.45, 1.0), a.sin() * pr, 0.0]);
    }
    out
}

/// Offset particles by up to `amount * spacing` per axis (breaks lattice terracing, like a real solver's noise).
pub fn jitter(particles: &mut [[f32; 4]], spacing: f32, amount: f32, seed: u64) {
    let mut rng = Rng(seed);
    for p in particles.iter_mut() {
        for k in 0..3 {
            p[k] += rng.range(-1.0, 1.0) * amount * spacing;
        }
    }
}
