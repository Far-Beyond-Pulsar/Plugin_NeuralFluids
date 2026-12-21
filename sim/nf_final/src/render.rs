//! (5) Render cost: the volume march at 960x540 and 1920x1080 for 64^3 / 128^3 volumes, network on/off, 1 spp (plume and a
//! dense smoke ball), and the liquid renderer at 960x540 for 0.5 M, 1 M and 3 M particles.
use crate::*;
use nf_render::procedural::*;
use nf_render::*;
use std::sync::Arc;
use std::time::Instant;

pub fn up(gpu: &Gpu, data: &[f32]) -> wgpu::Buffer {
    let b = gpu.storage("e", (data.len() * 4) as u64);
    gpu.upload(&b, data);
    b
}

pub fn cam(w: u32, h: u32, eye: [f32; 3], target: [f32; 3], fov: f32) -> Camera {
    Camera { eye, target, up: [0.0, 1.0, 0.0], fov_y: fov, width: w, height: h }
}

/// (scene, field) of the two volume scenes at `n`^3 covering 1.28 m.
fn volume_scene(name: &str, n: u32, w: u32, h: u32) -> (Scene, Vec<f32>) {
    let dims = [n; 3];
    if name == "smoke_ball" {
        let mut scene = Scene::new(cam(w, h, [0.0, 0.75, -2.3], [0.0, 0.64, 0.0], 0.75));
        scene.sun.dir = [0.75, 0.5, 0.55];
        (scene, smoke_ball(dims, 70.0, 4))
    } else {
        let mut scene = Scene::new(cam(w, h, [1.6, 0.9, -2.2], [0.0, 0.6, 0.0], 0.8));
        scene.sun.dir = [-0.7, 0.5, 0.55];
        scene.colliders.push(Collider { shape: Shape::Sphere { centre: [-0.55, 0.22, -0.2], radius: 0.22 }, colour: [0.85, 0.25, 0.2], reflectivity: 0.25 });
        (scene, plume(dims, 60.0, 9))
    }
}

/// Returns (GPU ms per frame from timestamps, one per frame; pipelined wall ms per frame).
fn volume_one(gpu: &Arc<Gpu>, r: &mut Renderer, name: &str, n: u32, w: u32, h: u32, network: bool, frames: usize) -> (Vec<f64>, f64) {
    let (scene, field) = volume_scene(name, n, w, h);
    let ext = up(gpu, &field);
    let dx = 1.28 / n as f32;
    let v = VolumeSource { dims: [n; 3], origin: [-0.64, 0.0, -0.64], dx, extinction: Some(&ext), colour: VolumeColour::Uniform([0.92; 3]), extinction_scale: 1.0 };
    let mut o = RenderOptions { samples: 1, ..Default::default() };
    o.volume.network = network;
    for _ in 0..30 {
        r.render_to_buffer(&scene, Some(&v), None, &o);
    }
    gpu.sync();
    r.gpu_timing = true;
    let mut ms = vec![];
    for _ in 0..frames {
        r.render_to_buffer(&scene, Some(&v), None, &o);
        ms.push(r.last_gpu_ms);
    }
    r.gpu_timing = false;
    gpu.sync();
    let t0 = Instant::now();
    for _ in 0..frames {
        r.render_to_buffer(&scene, Some(&v), None, &o);
    }
    gpu.sync();
    (ms, t0.elapsed().as_secs_f64() * 1e3 / frames as f64)
}

fn liquid_one(gpu: &Arc<Gpu>, r: &mut Renderer, target: usize, hero: bool, frames: usize) -> (Vec<f64>, f64, usize) {
    let (bmin, bmax) = ([-1.2f32, 0.0, -1.2], [1.2f32, 0.45, 1.2]);
    let vol = (bmax[0] - bmin[0]) * (bmax[1] - bmin[1]) * (bmax[2] - bmin[2]);
    let spacing = (vol / target as f32).cbrt();
    let mut parts = lattice_particles(bmin, bmax, spacing, |p| {
        let top = 0.4 + 0.015 * (p[0] * 5.0).sin() * (p[2] * 4.0).cos();
        if p[1] <= top { Some(0.0) } else { None }
    });
    jitter(&mut parts, spacing, 0.3, 5);
    let count = parts.len();
    let pb = gpu.storage("parts", (count * 16) as u64);
    gpu.upload(&pb, &parts);
    drop(parts);
    let mut scene = Scene::new(cam(960, 540, [0.0, 1.2, -2.7], [0.0, 0.3, 0.0], 0.8));
    scene.sun.dir = [0.5, 0.75, -0.35];
    scene.colliders.push(Collider { shape: Shape::Sphere { centre: [0.1, 0.38, 0.0], radius: 0.28 }, colour: [0.9, 0.35, 0.15], reflectivity: 0.15 });
    let vel = gpu.storage("vel", (count * 16) as u64);
    if hero {
        r.look = LiquidLook { mean_position_r0: 0.66, blur_passes: 2, blur: 0.5, mirror_walls: 55, max_cells_axis: 512, foam: 0.8, foam_speed: 3.5, caustics: 0.8, glint: 1.0 };
        r.liquid_velocity = Some(vel);
    } else {
        r.look = LiquidLook::default();
        r.liquid_velocity = None;
    }
    let liq = LiquidSource {
        field: LiquidField::Particles { buffer: &pb, count: count as u32, spacing },
        box_min: [-1.3, -0.05, -1.3],
        box_max: [1.3, 0.6, 1.3],
        species: [LiquidSpecies::water(); 4],
        iso: if hero { 0.0 } else { 0.4 },
        ior: 1.33,
        cell: Some(spacing * 0.5),
        kernel: Some(if hero { 2.6 } else { 2.0 }),
    };
    let o = RenderOptions { samples: 1, liquid_shadow: 0.5, ..Default::default() };
    for _ in 0..10 {
        r.render_to_buffer(&scene, None, Some(&liq), &o);
    }
    gpu.sync();
    r.gpu_timing = true;
    let mut ms = vec![];
    for _ in 0..frames {
        r.render_to_buffer(&scene, None, Some(&liq), &o);
        ms.push(r.last_gpu_ms);
    }
    r.gpu_timing = false;
    gpu.sync();
    let t0 = Instant::now();
    for _ in 0..frames {
        r.render_to_buffer(&scene, None, Some(&liq), &o);
    }
    gpu.sync();
    let p = t0.elapsed().as_secs_f64() * 1e3 / frames as f64;
    r.liquid_velocity = None;
    r.look = LiquidLook::default();
    (ms, p, count)
}

pub fn run(gpu: &Arc<Gpu>) {
    let mut csv = Csv::new("render_cost", gpu);
    csv.comment("render_cost: volume march (prepare + mip pyramid + march + resolve) of one frame, 1 spp, ms_interval 2, 12 self-shadow probes, ground + collider; GPU ms per frame from timestamps around the whole frame (one frame per submit, synced), ms_pipelined = wall clock per frame with pipelined submits.\nvariant = <grid>_<resolution>_<net on|off>; fields are procedural (nf_render::procedural), not simulation states. 3 rounds alternating the variants, averaged.\nliquid_render: 960x540 1 spp, splat + surface + shading each frame, lattice pool (particle count in `particles`); style classic = density iso-surface, hero = mean-position surface + blur + mirror walls + foam + caustics + glint (velocity buffer is zero: foam cost does not depend on it).");
    let mut r = Renderer::new(gpu);
    let frames = 200;
    let (ub, _) = quiet(gpu, "render volume");
    struct V {
        scene: &'static str,
        n: u32,
        res: (u32, u32),
        net: bool,
    }
    let mut vs = vec![];
    for scene in ["plume", "smoke_ball"] {
        for n in [64u32, 128] {
            for res in [(960u32, 540u32), (1920, 1080)] {
                for net in [true, false] {
                    vs.push(V { scene, n, res, net });
                }
            }
        }
    }
    let mut acc: Vec<(Vec<Stats>, Vec<f64>)> = vs.iter().map(|_| (vec![], vec![])).collect();
    for _ in 0..3 {
        for (i, v) in vs.iter().enumerate() {
            let (ms, p) = volume_one(gpu, &mut r, v.scene, v.n, v.res.0, v.res.1, v.net, frames);
            acc[i].0.push(stats(&ms));
            acc[i].1.push(p);
        }
    }
    let ua = gpu_util(3);
    for (i, v) in vs.iter().enumerate() {
        let var = format!("n{}_{}x{}_net_{}", v.n, v.res.0, v.res.1, if v.net { "on" } else { "off" });
        let st = average_rounds(&acc[i].0);
        csv.row("render_cost", v.scene, &var, "grid_n", v.n as f64, "cells");
        csv.row("render_cost", v.scene, &var, "width", v.res.0 as f64, "px");
        csv.stats("render_cost", v.scene, &var, &st);
        csv.row("render_cost", v.scene, &var, "ms_pipelined", mean(&acc[i].1), "ms");
        csv.util("render_cost", v.scene, &var, ub, ua);
        eprintln!("{:10} {var:26} {:6.3} ms (min {:.3} p95 {:.3})  pipelined {:.3}", v.scene, st.median, st.min, st.p95, mean(&acc[i].1));
    }
    // fps_vs_grid render rows: plume, 960x540, network on, grid sweep
    let (ub, _) = quiet(gpu, "render sweep");
    let grids = [32u32, 48, 64, 96, 128, 160];
    let mut sweep: Vec<Vec<f64>> = grids.iter().map(|_| vec![]).collect();
    let mut sweep_p: Vec<Vec<f64>> = grids.iter().map(|_| vec![]).collect();
    for _ in 0..3 {
        for (i, n) in grids.iter().enumerate() {
            let (ms, p) = volume_one(gpu, &mut r, "plume", *n, 960, 540, true, frames);
            sweep[i].push(stats(&ms).median);
            sweep_p[i].push(p);
        }
    }
    for (i, n) in grids.iter().enumerate() {
        let var = format!("n{n}");
        csv.row("fps_vs_grid", "render", &var, "grid_n", *n as f64, "cells");
        csv.row("fps_vs_grid", "render", &var, "ms_median", mean(&sweep[i]), "ms");
        csv.row("fps_vs_grid", "render", &var, "ms_pipelined", mean(&sweep_p[i]), "ms");
        eprintln!("render sweep n{n}: {:.3} ms", mean(&sweep[i]));
    }
    csv.util("fps_vs_grid", "render", "sweep", ub, gpu_util(3));
    csv.save();
    // liquid
    let (ub, _) = quiet(gpu, "render liquid");
    for target in [500_000usize, 1_000_000, 3_000_000] {
        for hero in [false, true] {
            let mut rounds = vec![];
            let mut pp = vec![];
            let mut count = 0;
            for _ in 0..2 {
                let (ms, p, c) = liquid_one(gpu, &mut r, target, hero, 100);
                rounds.push(stats(&ms));
                pp.push(p);
                count = c;
            }
            let st = average_rounds(&rounds);
            let (scene, var) = (if hero { "hero" } else { "classic" }, format!("p{count}"));
            csv.row("liquid_render", scene, &var, "particles", count as f64, "");
            csv.stats("liquid_render", scene, &var, &st);
            csv.row("liquid_render", scene, &var, "ms_pipelined", mean(&pp), "ms");
            csv.util("liquid_render", scene, &var, ub, gpu_util(2));
            eprintln!("liquid {scene:8} {count:8} particles: {:7.3} ms (min {:.3} p95 {:.3}) pipelined {:.3}", st.median, st.min, st.p95, mean(&pp));
        }
    }
    csv.save();
}
