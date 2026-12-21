//! Draws the README's liquid GIF into `docs/images/`:
//!
//! ```text
//! cargo run --release -p helio-pass-neural-fluids --example liquid_demo
//! ```
//!
//! The liquid simulation runs for real on the device (the plugin's own
//! solver, a half-box fill released against a collider), and each frame's
//! density grid is read back and marched on the CPU — the same mirror
//! `readme_charts` and `sim_gifs` draw with, over the solver's output instead
//! of a preset. It is not a frame from the engine.

use std::io::BufWriter;
use std::path::PathBuf;

use helio_pass_neural_fluids::NeuralFluidsVolumeRow;
use image::{Delay, Frame as AnimFrame, RgbaImage};
use image::codecs::gif::{GifEncoder, Repeat};

const SIDE: usize = 48;
const WIDTH: usize = 480;
const HEIGHT: usize = 320;
const SUPERSAMPLE: usize = 2;
const STEPS: usize = 128;
const FRAMES: usize = 30;
const EVERY: usize = 5;
/// The loop's length in solver steps.
const TOTAL: usize = FRAMES * EVERY;
const DELAY_MS: u32 = 80;

/// One half-precision float, as the density texture stores it.
fn f16(h: u16) -> f32 {
    let h = h as u32;
    let sign = (h & 0x8000) << 16;
    let exp = (h >> 10) & 0x1f;
    let frac = h & 0x3ff;
    let bits = if exp == 0 {
        if frac == 0 {
            sign
        } else {
            let mut e = 127i32 - 15 + 1;
            let mut m = frac;
            while m & 0x400 == 0 {
                m <<= 1;
                e -= 1;
            }
            sign | ((e as u32) << 23) | ((m & 0x3ff) << 13)
        }
    } else if exp == 31 {
        sign | 0x7f80_0000 | (frac << 13)
    } else {
        sign | ((exp as u32 + 127 - 15) << 23) | (frac << 13)
    };
    f32::from_bits(bits)
}

fn main() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let dir = root.join("../docs/images");
    std::fs::create_dir_all(&dir).expect("docs/images");

    let instance = wgpu::Instance::default();
    let Ok(adapter) = pollster::block_on(instance.request_adapter(&Default::default())) else {
        eprintln!("no GPU adapter: skipped");
        return;
    };
    let (device, queue) = pollster::block_on(adapter.request_device(&Default::default())).unwrap();
    use wgpu::BufferUsages as U;
    let buffer = |size: u64, usage| {
        device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size,
            usage,
            mapped_at_creation: false,
        })
    };

    // The tank: a 2 m box of water-tinted medium.
    let row = NeuralFluidsVolumeRow {
        inv: [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]],
        enabled: 1,
        shape_key: helio_pass_neural_fluids::LIQUID_SHAPE_KEY,
        density: 1.0,
        anisotropy: 0.3,
        albedo: [0.12, 0.42, 0.52, 1.0],
        emission: [0.0; 4],
        extent: [1.0, 1.0, 1.0, 1.0],
    };
    let rows = buffer(112, U::STORAGE | U::COPY_DST);
    queue.write_buffer(&rows, 0, bytemuck::bytes_of(&row));
    // One collider in the tank's far half: the break splashes against it. The
    // row maps the box's local metres into the frame's [-1, 1] cube, so the
    // collider at local (1.3, 0.5, 1.0) sits at frame (0.3, -0.5, 0.0).
    let obstacle = helio_pass_neural_fluids::NeuralFluidsObstacleRow {
        inv: [
            [1.0, 0.0, 0.0, -0.3],
            [0.0, 1.0, 0.0, 0.5],
            [0.0, 0.0, 1.0, 0.0],
        ],
        kind: 0,
        dims: [0.25, 0.5, 0.25],
        softness: 0.05,
        strength: 1.0,
        _pad: [0; 2],
    };
    let obstacles = buffer(80, U::STORAGE | U::COPY_DST);
    queue.write_buffer(&obstacles, 0, bytemuck::bytes_of(&obstacle));
    // The density texture the solver uploads into, read back per frame.
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: None,
        size: wgpu::Extent3d {
            width: SIDE as u32,
            height: SIDE as u32,
            depth_or_array_layers: SIDE as u32,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D3,
        format: wgpu::TextureFormat::Rgba16Float,
        usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let view = tex.create_view(&Default::default());

    let count = 8000u32;
    let mut slot = None;
    helio_pass_neural_fluids::liquid::ensure(
        &mut slot,
        &device,
        SIDE as u32,
        1,
        &[0],
        count,
        0.2,
        &rows,
        &obstacles,
        [view.clone(), view.clone()],
    );

    let staging = buffer(512 * SIDE as u64 * SIDE as u64, U::MAP_READ | U::COPY_DST);
    let mut frames: Vec<Vec<u8>> = Vec::new();
    for step in 0..TOTAL {
        helio_pass_neural_fluids::liquid::step(
            &mut slot,
            &device,
            &queue,
            1.0 / 60.0,
            0.1,
            0.2,
            0.5,
            0,
            SIDE as u32,
            1,
        );
        if step % EVERY != 0 {
            continue;
        }
        // The frame's density, off the device.
        let mut cmds = device.create_command_encoder(&Default::default());
        cmds.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &staging,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    // 48 texels of 8 bytes, padded to the copy alignment.
                    bytes_per_row: Some(512),
                    rows_per_image: Some(SIDE as u32),
                },
            },
            wgpu::Extent3d {
                width: SIDE as u32,
                height: SIDE as u32,
                depth_or_array_layers: SIDE as u32,
            },
        );
        queue.submit([cmds.finish()]);
        staging.slice(..).map_async(wgpu::MapMode::Read, |r| r.unwrap());
        device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        let data = staging.slice(..).get_mapped_range().expect("mapped");
        let mut grid = vec![0.0f32; SIDE * SIDE * SIDE];
        for z in 0..SIDE {
            for y in 0..SIDE {
                for x in 0..SIDE {
                    let base = 512 * (z * SIDE + y) + x * 8;
                    let lo = u16::from_le_bytes([data[base], data[base + 1]]);
                    grid[x + SIDE * y + SIDE * SIDE * z] = f16(lo);
                }
            }
        }
        drop(data);
        staging.unmap();
        let sum: f32 = grid.iter().sum();
        let max = grid.iter().cloned().fold(0.0f32, f32::max);
        let nan = grid.iter().any(|v| v.is_nan());
        println!(
            "frame {step}: density sum {sum:.1} max {max:.3} nan {nan} pos0 {:.2},{:.2},{:.2}",
            grid[0],
            grid[1],
            grid[2]
        );
        frames.push(render(&grid));
        println!("liquid_demo: frame {}/{}", frames.len(), FRAMES);
    }

    let file = BufWriter::new(std::fs::File::create(dir.join("sim_liquid.gif")).expect("create"));
    let mut encoder = GifEncoder::new(file);
    encoder.set_repeat(Repeat::Infinite).expect("loop");
    let delay = Delay::from_numer_denom_ms(DELAY_MS, 1);
    let anim: Vec<AnimFrame> = frames
        .iter()
        .map(|rgb| {
            let rgba: Vec<u8> = rgb.chunks_exact(3).flat_map(|p| [p[0], p[1], p[2], 255u8]).collect();
            let img = RgbaImage::from_raw(WIDTH as u32, HEIGHT as u32, rgba).expect("image");
            AnimFrame::from_parts(img, 0, 0, delay)
        })
        .collect();
    encoder.encode_frames(anim).expect("encode");
    println!("liquid_demo: wrote sim_liquid.gif");
}

// ── The march: the CPU mirror, over the solver's density grid ────────────────

const PI: f32 = std::f32::consts::PI;

fn density(grid: &[f32], p: [f32; 3]) -> f32 {
    // Trilinear over the grid, 0 outside the box.
    let q = [p[0] / 2.0 * SIDE as f32 - 0.5, p[1] / 2.0 * SIDE as f32 - 0.5, p[2] / 2.0 * SIDE as f32 - 0.5];
    if q[0] < 0.0 || q[1] < 0.0 || q[2] < 0.0 || q[0] > SIDE as f32 - 1.0 || q[1] > SIDE as f32 - 1.0 || q[2] > SIDE as f32 - 1.0 {
        return 0.0;
    }
    let i = [q[0] as usize, q[1] as usize, q[2] as usize];
    let f = [q[0] - i[0] as f32, q[1] - i[1] as f32, q[2] - i[2] as f32];
    let at = |x: usize, y: usize, z: usize| grid[x + SIDE * y + SIDE * SIDE * z];
    let mut sum = 0.0;
    for dz in 0..2 {
        for dy in 0..2 {
            for dx in 0..2 {
                let w = if dx == 0 { 1.0 - f[0] } else { f[0] }
                    * if dy == 0 { 1.0 - f[1] } else { f[1] }
                    * if dz == 0 { 1.0 - f[2] } else { f[2] };
                sum += at(
                    (i[0] + dx).min(SIDE - 1),
                    (i[1] + dy).min(SIDE - 1),
                    (i[2] + dz).min(SIDE - 1),
                ) * w;
            }
        }
    }
    sum
}

/// The collider's box, shaded so the splash reads against it.
fn obstacle_hit(origin: [f32; 3], dir: [f32; 3]) -> Option<f32> {
    let c = [1.3f32, 0.5, 1.0];
    let h = [0.25f32, 0.5, 0.25];
    let (mut lo, mut hi) = (f32::NEG_INFINITY, f32::INFINITY);
    for k in 0..3 {
        if dir[k].abs() < 1e-7 {
            if origin[k] < c[k] - h[k] || origin[k] > c[k] + h[k] {
                return None;
            }
            continue;
        }
        let mut t1 = (c[k] - h[k] - origin[k]) / dir[k];
        let mut t2 = (c[k] + h[k] - origin[k]) / dir[k];
        if t1 > t2 {
            std::mem::swap(&mut t1, &mut t2);
        }
        lo = lo.max(t1);
        hi = hi.min(t2);
    }
    if hi >= lo.max(0.0) {
        Some(lo.max(0.0))
    } else {
        None
    }
}

fn render(grid: &[f32]) -> Vec<u8> {
    let eye = [4.3f32, 2.3, 4.5];
    let target = [1.0f32, 0.9, 1.0];
    let forward = norm([target[0] - eye[0], target[1] - eye[1], target[2] - eye[2]]);
    let right = norm(cross(forward, [0.0, 1.0, 0.0]));
    let up = cross(right, forward);
    let sun = norm([-0.5f32, 0.7, -0.3]);
    let sun_col = [9.0f32, 8.2, 7.0];
    let albedo = [0.12f32, 0.42, 0.52];
    let sigma = 10.0f32;
    let g = 0.3f32;
    let (w, h) = (WIDTH * SUPERSAMPLE, HEIGHT * SUPERSAMPLE);
    let mut out = vec![0u8; WIDTH * HEIGHT * 3];
    // One ray per supersampled pixel, on all cores.
    let threads = std::thread::available_parallelism().map_or(4, usize::from);
    let band_len = w * h.div_ceil(threads);
    let mut rays = vec![[0.0f32; 3]; w * h];
    std::thread::scope(|scope| {
        for (band, chunk) in rays.chunks_mut(band_len).enumerate() {
            let start = band * band_len;
            scope.spawn(move || {
                for (n, pixel) in chunk.iter_mut().enumerate() {
                    let g = start + n;
                    let (x, y) = (g % w, g / w);
                    let u = (x as f32 + 0.5) / w as f32 * 2.0 - 1.0;
                    let v = 1.0 - (y as f32 + 0.5) / h as f32 * 2.0;
                    *pixel = norm([
                        forward[0] + right[0] * (u * 0.45) + up[0] * (v * 0.30),
                        forward[1] + right[1] * (u * 0.45) + up[1] * (v * 0.30),
                        forward[2] + right[2] * (u * 0.45) + up[2] * (v * 0.30),
                    ]);
                }
            });
        }
    });
    let mut sums = vec![[0u32; 3]; WIDTH * HEIGHT];
    for (n, dir) in rays.iter().enumerate() {
        let (x, y) = (n % w / SUPERSAMPLE, n / w / SUPERSAMPLE);
        let col = march(grid, eye, *dir, sun, sun_col, albedo, sigma, g);
        let c = tonemap(col);
        for k in 0..3 {
            sums[x + y * WIDTH][k] += c[k] as u32;
        }
    }
    let denom = (SUPERSAMPLE * SUPERSAMPLE) as u32;
    for i in 0..WIDTH * HEIGHT {
        out[3 * i..3 * i + 3].copy_from_slice(&sums[i].map(|s| (s / denom) as u8));
    }
    out
}

fn norm(v: [f32; 3]) -> [f32; 3] {
    let l = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt().max(1e-8);
    [v[0] / l, v[1] / l, v[2] / l]
}

fn cross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn march(
    grid: &[f32],
    eye: [f32; 3],
    dir: [f32; 3],
    sun: [f32; 3],
    sun_col: [f32; 3],
    albedo: [f32; 3],
    sigma: f32,
    g: f32,
) -> [f32; 3] {
    // The slab through the box.
    let (mut lo, mut hi) = (0.0f32, f32::INFINITY);
    for k in 0..3 {
        if dir[k].abs() < 1e-7 {
            if eye[k] < 0.0 || eye[k] > 2.0 {
                return background(dir, sun);
            }
            continue;
        }
        let mut t1 = (0.0 - eye[k]) / dir[k];
        let mut t2 = (2.0 - eye[k]) / dir[k];
        if t1 > t2 {
            std::mem::swap(&mut t1, &mut t2);
        }
        lo = lo.max(t1);
        hi = hi.min(t2);
    }
    if hi <= lo {
        return background(dir, sun);
    }
    let mut trans = 1.0f32;
    let mut scatter = [0.0f32; 3];
    let dt = (hi - lo) / STEPS as f32;
    let phase = {
        let c = dir[0] * sun[0] + dir[1] * sun[1] + dir[2] * sun[2];
        let d = (1.0 + g * g - 2.0 * g * c).max(1e-4);
        (1.0 - g * g) / (4.0 * PI * d.powf(1.5))
    };
    let mut since = usize::MAX;
    for i in 0..STEPS {
        let p = [
            eye[0] + dir[0] * (lo + (i as f32 + 0.5) * dt),
            eye[1] + dir[1] * (lo + (i as f32 + 0.5) * dt),
            eye[2] + dir[2] * (lo + (i as f32 + 0.5) * dt),
        ];
        let rho = density(grid, p);
        since += 1;
        if rho <= 0.0 {
            continue;
        }
        let keep = (-(rho * sigma * dt)).exp();
        let taken = trans * (1.0 - keep);
        // Single scattering toward the sun, plus a cheap multiple-scattering
        // lift so the medium reads as thick water, not smoke.
        let ms = if since >= 2 {
            let boost = 0.6 * (rho * sigma * dt).min(2.0);
            since = 0;
            boost
        } else {
            0.0
        };
        for k in 0..3 {
            scatter[k] += sun_col[k] * taken * albedo[k] * (phase + ms);
        }
        trans *= keep;
        if trans < 0.003 {
            break;
        }
    }
    let behind = if obstacle_hit(eye, dir).map_or(false, |t| t <= hi) {
        [0.05f32, 0.048, 0.045]
    } else {
        background(dir, sun)
    };
    let ambient = [0.02f32, 0.05, 0.07];
    [
        behind[0] * trans + scatter[0] + ambient[0],
        behind[1] * trans + scatter[1] + ambient[1],
        behind[2] * trans + scatter[2] + ambient[2],
    ]
}

fn background(dir: [f32; 3], sun: [f32; 3]) -> [f32; 3] {
    let up = dir[1].max(0.0);
    let base = [0.10f32, 0.13, 0.18];
    let zen = [0.02f32, 0.03, 0.06];
    let toward = (dir[0] * sun[0] + dir[1] * sun[1] + dir[2] * sun[2]).max(0.0);
    [
        base[0] + (zen[0] - base[0]) * up + 8.0 * toward.powi(8),
        base[1] + (zen[1] - base[1]) * up + 7.0 * toward.powi(8),
        base[2] + (zen[2] - base[2]) * up + 6.0 * toward.powi(8),
    ]
}

fn tonemap(c: [f32; 3]) -> [u8; 3] {
    c.map(|v| {
        let v = (v * 0.62).max(0.0);
        let m = (v * (v * 2.51 + 0.03)) / (v * (v * 2.43 + 0.59) + 0.14);
        let s = if m <= 0.003_130_8 {
            12.92 * m
        } else {
            1.055 * m.powf(1.0 / 2.4) - 0.055
        };
        (s.clamp(0.0, 1.0) * 255.0).round() as u8
    })
}