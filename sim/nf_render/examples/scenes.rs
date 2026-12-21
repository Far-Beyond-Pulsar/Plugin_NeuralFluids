//! Renders the test scenes into `out/nf_render/` (run from `sim/`):
//! `cargo run -p nf_render --release --example scenes [name]`

use nf_core::Gpu;
use nf_render::procedural::*;
use nf_render::*;

const OUT: &str = "out/nf_render";

fn up(gpu: &Gpu, data: &[f32]) -> wgpu::Buffer {
    let b = gpu.storage("e", (data.len() * 4) as u64);
    gpu.upload(&b, data);
    b
}
fn up4(gpu: &Gpu, data: &[[f32; 4]]) -> wgpu::Buffer {
    let b = gpu.storage("e4", (data.len() * 16) as u64);
    gpu.upload(&b, data);
    b
}
fn cam(w: u32, h: u32, eye: [f32; 3], target: [f32; 3], fov: f32) -> Camera {
    Camera { eye, target, up: [0.0, 1.0, 0.0], fov_y: fov, width: w, height: h }
}
fn lerp3(a: [f32; 3], b: [f32; 3], t: f32) -> [f32; 3] {
    [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t]
}

fn main() {
    let which: Option<String> = std::env::args().nth(1);
    let want = |n: &str| which.as_deref().map_or(true, |w| w == n);
    let gpu = Gpu::new().expect("gpu");
    println!("adapter {}", gpu.adapter_name);
    let mut r = Renderer::new(&gpu);
    let (w, h) = (960u32, 540u32);
    let exposure = 1.0f32;

    // 1. Smoke ball, lit, with and without the network.
    if want("smoke_ball") {
        let dims = [128u32; 3];
        let ext = up(&gpu, &smoke_ball(dims, 70.0, 4));
        let mut scene = Scene::new(cam(w, h, [0.0, 0.75, -2.3], [0.0, 0.64, 0.0], 0.75));
        scene.sun.dir = [0.75, 0.5, 0.55];
        let v = VolumeSource { dims, origin: [-0.64, 0.0, -0.64], dx: 0.01, extinction: Some(&ext), colour: VolumeColour::Uniform([0.92; 3]), extinction_scale: 1.0 };
        let mut o = RenderOptions { samples: 4, ..Default::default() };
        o.measure = true;
        let a = r.render(&scene, Some(&v), None, &o);
        println!("smoke_ball network on: {:.1} ms (4 spp)", r.last_ms);
        save_png(format!("{OUT}/smoke_ball.png"), &a, w, h, exposure).unwrap();
        o.volume.network = false;
        let b = r.render(&scene, Some(&v), None, &o);
        save_png(format!("{OUT}/smoke_ball_nonet.png"), &b, w, h, exposure).unwrap();
    }

    // 2. Plume of procedural noise density.
    if want("plume") {
        let dims = [128u32; 3];
        let ext = up(&gpu, &plume(dims, 60.0, 9));
        let mut scene = Scene::new(cam(w, h, [1.6, 0.9, -2.2], [0.0, 0.6, 0.0], 0.8));
        scene.sun.dir = [-0.7, 0.5, 0.55];
        scene.colliders.push(Collider { shape: Shape::Sphere { centre: [-0.55, 0.22, -0.2], radius: 0.22 }, colour: [0.85, 0.25, 0.2], reflectivity: 0.25 });
        let v = VolumeSource { dims, origin: [-0.64, 0.0, -0.64], dx: 0.01, extinction: Some(&ext), colour: VolumeColour::Uniform([0.9; 3]), extinction_scale: 1.0 };
        let o = RenderOptions { samples: 4, ..Default::default() };
        let a = r.render(&scene, Some(&v), None, &o);
        save_png(format!("{OUT}/plume.png"), &a, w, h, exposure).unwrap();
    }

    // 3. Mixed two-colour volume (two species).
    if want("mixed") {
        let dims = [128u32; 3];
        let n = (dims[0] * dims[1] * dims[2]) as usize;
        let a = plume(dims, 1.0, 21);
        let b = plume(dims, 1.0, 22);
        let mut frac = vec![[0.0f32; 4]; n];
        for z in 0..dims[2] {
            for y in 0..dims[1] {
                for x in 0..dims[0] {
                    let i = (x + dims[0] * (y + dims[1] * z)) as usize;
                    // two plumes side by side that overlap in the middle
                    let sx = (x as f32 / dims[0] as f32 - 0.5) * 2.0;
                    let wa = (1.0 - ((sx + 0.25).abs() * 2.2)).clamp(0.0, 1.0);
                    let wb = (1.0 - ((sx - 0.25).abs() * 2.2)).clamp(0.0, 1.0);
                    frac[i] = [a[i] * wa, b[i] * wb, 0.0, 0.0];
                }
            }
        }
        let fb = up4(&gpu, &frac);
        let mut scene = Scene::new(cam(w, h, [0.4, 0.8, -2.3], [0.0, 0.6, 0.0], 0.8));
        scene.sun.dir = [0.4, 0.6, -0.6];
        let v = VolumeSource {
            dims,
            origin: [-0.64, 0.0, -0.64],
            dx: 0.01,
            extinction: None,
            colour: VolumeColour::Species {
                fractions: &fb,
                species: [
                    SpeciesVolume { extinction: 70.0, albedo: [0.95, 0.35, 0.18] },
                    SpeciesVolume { extinction: 70.0, albedo: [0.25, 0.55, 0.95] },
                    SpeciesVolume { extinction: 0.0, albedo: [1.0; 3] },
                    SpeciesVolume { extinction: 0.0, albedo: [1.0; 3] },
                ],
            },
            extinction_scale: 1.0,
        };
        let o = RenderOptions { samples: 4, ..Default::default() };
        let a = r.render(&scene, Some(&v), None, &o);
        save_png(format!("{OUT}/mixed.png"), &a, w, h, exposure).unwrap();
    }

    // 4. Pool of particles with a ball collider in it.
    if want("pool") {
        let spacing = 0.03f32;
        let parts = lattice_particles([-1.2, 0.0, -1.2], [1.2, 0.45, 1.2], spacing, |p| {
            // gentle wave on the surface
            let top = 0.4 + 0.015 * (p[0] * 5.0).sin() * (p[2] * 4.0).cos();
            if p[1] <= top && (p[0] * p[0] + p[2] * p[2] > 0.25 * 0.25 || p[1] > 0.0) {
                Some(0.0)
            } else {
                None
            }
        });
        println!("pool particles {}", parts.len());
        let mut parts = parts; jitter(&mut parts, spacing, 0.2, 5);
        let pb = up4(&gpu, &parts);
        let mut scene = Scene::new(cam(w, h, [0.0, 1.2, -2.7], [0.0, 0.3, 0.0], 0.8));
        scene.sun.dir = [0.5, 0.75, -0.35];
        scene.colliders.push(Collider { shape: Shape::Sphere { centre: [0.1, 0.38, 0.0], radius: 0.28 }, colour: [0.9, 0.35, 0.15], reflectivity: 0.15 });
        let liq = LiquidSource {
            field: LiquidField::Particles { buffer: &pb, count: parts.len() as u32, spacing },
            box_min: [-1.3, -0.05, -1.3],
            box_max: [1.3, 0.6, 1.3],
            species: [LiquidSpecies::water(); 4],
            iso: 0.4,
            ior: 1.33,
            cell: None,
            kernel: Some(2.0),
        };
        let mut o = RenderOptions { samples: 4, ..Default::default() };
        o.measure = true;
        let a = r.render(&scene, None, Some(&liq), &o);
        println!("pool {:.1} ms (4 spp)", r.last_ms);
        save_png(format!("{OUT}/pool.png"), &a, w, h, exposure).unwrap();
    }

    // 5. Droplets splashing.
    if want("splash") {
        let spacing = 0.04f32;
        let mut parts = splash(spacing, 11);
        jitter(&mut parts, spacing, 0.3, 6);
        println!("splash particles {}", parts.len());
        let pb = up4(&gpu, &parts);
        let mut scene = Scene::new(cam(w, h, [0.0, 0.7, -2.6], [0.0, 0.4, 0.0], 0.8));
        scene.sun.dir = [0.5, 0.75, -0.35];
        let liq = LiquidSource {
            field: LiquidField::Particles { buffer: &pb, count: parts.len() as u32, spacing },
            box_min: [-1.1, -0.05, -1.1],
            box_max: [1.1, 1.3, 1.1],
            species: [LiquidSpecies::water(); 4],
            iso: 0.3,
            ior: 1.33,
            cell: None,
            kernel: None,
        };
        let o = RenderOptions { samples: 4, ..Default::default() };
        let a = r.render(&scene, None, Some(&liq), &o);
        save_png(format!("{OUT}/splash.png"), &a, w, h, exposure).unwrap();
    }

    // 6. GIF: orbit around the plume.
    if want("gif") {
        let dims = [128u32; 3];
        let ext = up(&gpu, &plume(dims, 60.0, 9));
        let v = VolumeSource { dims, origin: [-0.64, 0.0, -0.64], dx: 0.01, extinction: Some(&ext), colour: VolumeColour::Uniform([0.9; 3]), extinction_scale: 1.0 };
        let mut gif = GifWriter::new(format!("{OUT}/plume_orbit.gif"), 80, 2, 10, exposure).unwrap();
        let n = 24;
        for i in 0..n {
            let a = i as f32 / n as f32 * std::f32::consts::TAU;
            let mut scene = Scene::new(cam(640, 360, [2.3 * a.sin(), 0.9, -2.3 * a.cos()], [0.0, 0.6, 0.0], 0.8));
            scene.sun.dir = [-0.7, 0.5, 0.55];
            let o = RenderOptions { samples: 2, ..Default::default() };
            let img = r.render(&scene, Some(&v), None, &o);
            gif.add_frame_hdr(&img, 640, 360).unwrap();
        }
        println!("gif frames {}", gif.frames());
        let _ = lerp3([0.0; 3], [1.0; 3], 0.5);
    }
}
