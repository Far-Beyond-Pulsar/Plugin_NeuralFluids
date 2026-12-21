//! Runs the liquid scenes and renders PNG frame sequences + GIFs into `out/nf_liquid/` (run from `sim/`):
//! `cargo run -p nf_final --release --example render_scenes -- [scene|all] [--frames N] [--scale S] [--png-every K]`
use nf_core::Gpu;
use nf_liquid::scenes;
use nf_liquid::Shape as SimShape;
use nf_render::*;
use std::time::Instant;

const OUT: &str = "out/nf_liquid";

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let which = args.iter().find(|a| !a.starts_with("--") && args.iter().position(|b| b == *a).map_or(true, |i| i == 0 || !args[i - 1].starts_with("--"))).cloned().unwrap_or("all".into());
    let opt = |name: &str| args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).cloned();
    let frames_override: Option<u32> = opt("--frames").and_then(|v| v.parse().ok());
    let scale: f32 = opt("--scale").and_then(|v| v.parse().ok()).unwrap_or(1.0);
    let png_every: u32 = opt("--png-every").and_then(|v| v.parse().ok()).unwrap_or(1);
    let big = args.iter().any(|a| a == "--no-big");
    let gpu = Gpu::new().expect("gpu");
    println!("adapter {}", gpu.adapter_name);
    let mut r = Renderer::new(&gpu);
    let names: Vec<&str> = if which == "all" { scenes::names().to_vec() } else { vec![scenes::names().iter().find(|n| **n == which).copied().expect("unknown scene")] };
    for name in names {
        let mut sc = scenes::build(&gpu, name, scale);
        let frames = frames_override.unwrap_or(sc.info.frames);
        let dir = format!("{OUT}/{name}");
        let _ = std::fs::remove_dir_all(&dir);
        let mut gif = GifWriter::new(format!("{OUT}/{name}.gif"), 50, 1, 10, 1.0).unwrap();
        let (mut sim_ms, mut render_ms) = (0.0, 0.0);
        let d = sc.sys.cfg.domain();
        let spacing = sc.sys.cfg.dx / (sc.sys.cfg.particles_per_cell as f32).cbrt();
        for f in 0..frames {
            let t0 = Instant::now();
            sc.frame();
            gpu.sync();
            sim_ms += t0.elapsed().as_secs_f64() * 1000.0;
            let t1 = Instant::now();
            let render = |w: u32, h: u32, spp: u32, r: &mut Renderer| -> Vec<f32> {
                let mut scene = Scene::new(Camera { eye: sc.info.eye, target: sc.info.target, up: [0.0, 1.0, 0.0], fov_y: sc.info.fov, width: w, height: h });
                scene.sun.dir = sc.info.sun_dir;
                for (k, c) in sc.sys.cfg.colliders.iter().enumerate() {
                    let colour = sc.info.collider_colours.get(k).copied().unwrap_or([0.7; 3]);
                    let shape = match c.shape {
                        SimShape::Sphere { center, radius } => Shape::Sphere { centre: center, radius },
                        SimShape::Box { center, half } => Shape::Box { centre: center, half },
                        SimShape::Capsule { a, b, radius } => Shape::Capsule { a, b, radius },
                    };
                    scene.colliders.push(Collider { shape, colour, reflectivity: 0.08 });
                }
                if sc.info.tank_walls {
                    let t = 0.02;
                    let wall = [0.80, 0.82, 0.85];
                    for (c, hf) in [([d[0] * 0.5, d[1] * 0.5, d[2] + t], [d[0] * 0.5 + t * 2.0, d[1] * 0.5, t])] {
                        scene.colliders.push(Collider { shape: Shape::Box { centre: c, half: hf }, colour: wall, reflectivity: 0.05 });
                    }
                }
                let mut species = [LiquidSpecies::water(); 4];
                for (k, s) in sc.sys.cfg.species.iter().enumerate() {
                    species[k] = LiquidSpecies { absorption: s.absorption, scatter: s.colour };
                }
                let liq = LiquidSource {
                    field: LiquidField::Particles { buffer: sc.sys.particle_buffer(), count: sc.sys.particle_slots(), spacing },
                    box_min: [0.0, 0.0, 0.0],
                    box_max: d,
                    species,
                    iso: 0.4,
                    ior: 1.33,
                    cell: None,
                    kernel: Some(sc.info.kernel),
                };
                r.render(&scene, None, Some(&liq), &RenderOptions { samples: spp, ..Default::default() })
            };
            if f % png_every == 0 && !big {
                let img = render(960, 540, 4, &mut r);
                save_png(format!("{dir}/frame_{f:03}.png"), &img, 960, 540, 1.0).unwrap();
            }
            let img = render(640, 360, 4, &mut r);
            if big {
                save_png(format!("{dir}/small_{f:03}.png"), &img, 640, 360, 1.0).unwrap();
            }
            gif.add_frame_hdr(&img, 640, 360).unwrap();
            render_ms += t1.elapsed().as_secs_f64() * 1000.0;
            if f % 10 == 0 {
                let n = sc.sys.alive_count();
                println!("{name} frame {f}: {n} alive particles of {} slots, t {:.2}", sc.sys.particle_slots(), sc.sys.time);
            }
        }
        println!("{name}: {frames} frames, sim {:.1} ms/frame ({} steps), render {:.0} ms/frame (960x540 + 640x360, 4 spp)", sim_ms / frames as f64, sc.info.steps_per_frame, render_ms / frames as f64);
    }
}
