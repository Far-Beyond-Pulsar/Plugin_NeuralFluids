//! Hero liquid scenes: beauty GIF (800x450, 4 spp) and a 2x2 debug-view GIF per scene.
//! `cargo run -p nf_final --release --example liquid_hero -- <scene|all> [--scale S] [--frames N] [--png-every K]
//!   [--no-debug] [--classic] [--out DIR]`
//! Output: `out/liquid_hero/<scene>/beauty_NNN.png`, `debug_NNN.png`, `<scene>.gif`, `<scene>_debug.gif`.
use nf_core::Gpu;
use nf_liquid::hero;
use nf_liquid::scenes::Scene as SimScene;
use nf_liquid::{shape_sdf, Shape as SimShape};
use nf_render::*;
use std::time::Instant;

const BW: u32 = 800;
const BH: u32 = 450;
const PW: u32 = 640;
const PH: u32 = 360;

struct Style {
    look: LiquidLook,
    cell_mul: f32,
    iso: f32,
}

fn style(classic: bool) -> Style {
    if classic {
        Style { look: LiquidLook { max_cells_axis: 512, ..Default::default() }, cell_mul: 0.5, iso: 0.4 }
    } else {
        Style {
            look: LiquidLook { mean_position_r0: 0.66, blur_passes: 2, blur: 0.5, mirror_walls: 55, max_cells_axis: 512, foam: 0.8, foam_speed: 3.5, caustics: 0.8, glint: 1.0 },
            cell_mul: 0.8,
            iso: 0.0,
        }
    }
}

fn turbo(t: f32) -> [u8; 3] {
    let t = t.clamp(0.0, 1.0);
    let r = 0.13572138 + t * (4.6153926 + t * (-42.66032 + t * (132.13108 + t * (-152.94239 + t * 59.28637))));
    let g = 0.09140261 + t * (2.19418839 + t * (4.84296658 + t * (-14.18503333 + t * (4.27729857 + t * 2.82956604))));
    let b = 0.1066733 + t * (12.64194608 + t * (-60.58204836 + t * (110.36276771 + t * (-89.90310912 + t * 27.34824973))));
    [(r.clamp(0.0, 1.0) * 255.0) as u8, (g.clamp(0.0, 1.0) * 255.0) as u8, (b.clamp(0.0, 1.0) * 255.0) as u8]
}

fn viridis(t: f32) -> [u8; 3] {
    let t = t.clamp(0.0, 1.0);
    let r = 0.2777273 + t * (0.1050930 + t * (-0.3308618 + t * (-4.6342304 + t * (6.2282700 + t * (4.7763847 - 5.4354559 * t)))));
    let g = 0.0054134 + t * (1.4046134 + t * (0.2148475 + t * (-5.7991009 + t * (14.1799 + t * (-13.7451 + 4.64585 * t)))));
    let b = 0.3340998 + t * (1.3845901 + t * (0.0950952 + t * (-19.3309 + t * (56.6906 + t * (-65.3530 + 26.3124 * t)))));
    [(r.clamp(0.0, 1.0) * 255.0) as u8, (g.clamp(0.0, 1.0) * 255.0) as u8, (b.clamp(0.0, 1.0) * 255.0) as u8]
}

struct Cam {
    eye: [f32; 3],
    fwd: [f32; 3],
    right: [f32; 3],
    up: [f32; 3],
    th: f32,
    aspect: f32,
}
fn sub(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
fn dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn norm(a: [f32; 3]) -> [f32; 3] {
    let l = dot(a, a).sqrt().max(1e-20);
    [a[0] / l, a[1] / l, a[2] / l]
}
fn cross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}
impl Cam {
    fn new(eye: [f32; 3], target: [f32; 3], fov: f32, w: u32, h: u32) -> Cam {
        let fwd = norm(sub(target, eye));
        let right = norm(cross(fwd, [0.0, 1.0, 0.0]));
        let up = cross(right, fwd);
        Cam { eye, fwd, right, up, th: (fov * 0.5).tan(), aspect: w as f32 / h as f32 }
    }
    fn ray(&self, x: f32, y: f32, w: u32, h: u32) -> [f32; 3] {
        let nx = (x + 0.5) / w as f32 * 2.0 - 1.0;
        let ny = 1.0 - (y + 0.5) / h as f32 * 2.0;
        norm([
            self.fwd[0] + nx * self.th * self.aspect * self.right[0] + ny * self.th * self.up[0],
            self.fwd[1] + nx * self.th * self.aspect * self.right[1] + ny * self.th * self.up[1],
            self.fwd[2] + nx * self.th * self.aspect * self.right[2] + ny * self.th * self.up[2],
        ])
    }
    /// pixel, depth
    fn proj(&self, p: [f32; 3], w: u32, h: u32) -> Option<(f32, f32, f32)> {
        let v = sub(p, self.eye);
        let z = dot(v, self.fwd);
        if z < 0.05 {
            return None;
        }
        let x = dot(v, self.right) / (z * self.th * self.aspect);
        let y = dot(v, self.up) / (z * self.th);
        Some(((x * 0.5 + 0.5) * w as f32, (0.5 - y * 0.5) * h as f32, z))
    }
}

/// Backdrop of the speed panel: dim ground grid and flat-shaded colliders (sphere-traced on the CPU).
fn backdrop(cam: &Cam, cols: &[SimShape], w: u32, h: u32) -> Vec<[u8; 3]> {
    let mut img = vec![[14u8, 16, 22]; (w * h) as usize];
    for y in 0..h {
        for x in 0..w {
            let rd = cam.ray(x as f32, y as f32, w, h);
            let mut c = [14u8, 16, 22];
            if rd[1] < -1e-4 {
                let t = -cam.eye[1] / rd[1];
                let gx = cam.eye[0] + rd[0] * t;
                let gz = cam.eye[2] + rd[2] * t;
                let k = ((gx / 0.2).floor() + (gz / 0.2).floor()).rem_euclid(2.0);
                let v = if k < 1.0 { 30 } else { 22 };
                c = [v, v + 2, v + 6];
            }
            let mut t = 0.0f32;
            for _ in 0..64 {
                let p = [cam.eye[0] + rd[0] * t, cam.eye[1] + rd[1] * t, cam.eye[2] + rd[2] * t];
                let d = cols.iter().map(|s| shape_sdf(s, p)).fold(1e9f32, f32::min);
                if d < 2e-3 {
                    // normal by differences, shade
                    let e = 3e-3;
                    let f = |q: [f32; 3]| cols.iter().map(|s| shape_sdf(s, q)).fold(1e9f32, f32::min);
                    let n = norm([
                        f([p[0] + e, p[1], p[2]]) - f([p[0] - e, p[1], p[2]]),
                        f([p[0], p[1] + e, p[2]]) - f([p[0], p[1] - e, p[2]]),
                        f([p[0], p[1], p[2] + e]) - f([p[0], p[1], p[2] - e]),
                    ]);
                    let l = (0.35 + 0.65 * dot(n, norm([0.4, 0.8, -0.4])).max(0.0)) * 130.0;
                    c = [l as u8, l as u8, (l * 1.05) as u8];
                    break;
                }
                t += d.max(1e-3);
                if t > 12.0 {
                    break;
                }
            }
            img[(x + y * w) as usize] = c;
        }
    }
    img
}

fn put_rect(img: &mut [[u8; 3]], w: u32, x0: i32, y0: i32, x1: i32, y1: i32, c: [u8; 3]) {
    for y in y0.max(0)..=y1.min(PH as i32 - 1) {
        for x in x0.max(0)..=x1.min(w as i32 - 1) {
            img[(x as u32 + y as u32 * w) as usize] = c;
        }
    }
}

fn gradient_bar(img: &mut [[u8; 3]], x: i32, y: i32, w: i32, h: i32, f: fn(f32) -> [u8; 3]) {
    for j in 0..h {
        let c = f(1.0 - j as f32 / (h - 1) as f32);
        put_rect(img, PW, x, y + j, x + w - 1, y + j, c);
    }
}

fn panel_speed(cam: &Cam, back: &[[u8; 3]], pos: &[[f32; 4]], vel: &[[f32; 4]], spacing: f32, vmax: f32) -> Vec<[u8; 3]> {
    let mut img = back.to_vec();
    let mut zb = vec![f32::MAX; (PW * PH) as usize];
    let ppm = PH as f32 / (2.0 * cam.th);
    for (p, v) in pos.iter().zip(vel) {
        if p[3] < 0.0 {
            continue;
        }
        let Some((px, py, z)) = cam.proj([p[0], p[1], p[2]], PW, PH) else { continue };
        let r = ((spacing * 1.1 * ppm / z) * 0.5).max(0.7);
        let sp = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
        let c = turbo(sp / vmax);
        let (x0, x1, y0, y1) = ((px - r).floor() as i32, (px + r).ceil() as i32, (py - r).floor() as i32, (py + r).ceil() as i32);
        for y in y0.max(0)..=y1.min(PH as i32 - 1) {
            for x in x0.max(0)..=x1.min(PW as i32 - 1) {
                let i = (x as u32 + y as u32 * PW) as usize;
                if z < zb[i] {
                    zb[i] = z;
                    img[i] = c;
                }
            }
        }
    }
    img
}

struct Fields {
    q: Vec<f32>,
    label: Vec<u32>,
}

fn panel_pressure(f: &Fields, dims: [u32; 3], zslice: u32, p_scale: f32, pmax: f32) -> Vec<[u8; 3]> {
    let mut img = vec![[10u8, 10, 14]; (PW * PH) as usize];
    let (nx, ny) = (dims[0] as usize, dims[1] as usize);
    let s = ((PW as f32 - 110.0) / nx as f32).min((PH as f32 - 70.0) / ny as f32);
    let (ox, oy) = (14.0, PH as f32 - 14.0);
    for py in 0..PH {
        for px in 0..PW {
            let cx = ((px as f32 - ox) / s).floor();
            let cy = ((oy - py as f32) / s).floor();
            if cx < 0.0 || cy < 0.0 || cx >= nx as f32 || cy >= ny as f32 {
                continue;
            }
            let i = cx as usize + nx * (cy as usize + ny * zslice as usize);
            img[(px + py * PW) as usize] = match f.label[i] {
                2 => [90, 90, 96],
                1 => viridis(-f.q[i] * p_scale / pmax),
                _ => [18, 18, 26],
            };
        }
    }
    img
}

fn panel_top(pos: &[[f32; 4]], f: &Fields, dims: [u32; 3], dx: f32, hmax: f32) -> Vec<[u8; 3]> {
    let mut img = vec![[10u8, 10, 14]; (PW * PH) as usize];
    let (nx, ny, nz) = (dims[0] as usize, dims[1] as usize, dims[2] as usize);
    let mut height = vec![-1.0f32; nx * nz];
    for p in pos {
        if p[3] < 0.0 {
            continue;
        }
        let (cx, cz) = ((p[0] / dx) as usize, (p[2] / dx) as usize);
        if cx < nx && cz < nz {
            let h = &mut height[cx + nx * cz];
            if p[1] > *h {
                *h = p[1];
            }
        }
    }
    let s = ((PW as f32 - 110.0) / nx as f32).min((PH as f32 - 70.0) / nz as f32);
    let (ox, oy) = (14.0, PH as f32 - 14.0);
    for py in 0..PH {
        for px in 0..PW {
            let cx = ((px as f32 - ox) / s).floor();
            let cz = ((oy - py as f32) / s).floor();
            if cx < 0.0 || cz < 0.0 || cx >= nx as f32 || cz >= nz as f32 {
                continue;
            }
            let (cx, cz) = (cx as usize, cz as usize);
            let solid = (0..ny).any(|y| f.label[cx + nx * (y + ny * cz)] == 2 && y > 1);
            let h = height[cx + nx * cz];
            img[(px + py * PW) as usize] = if solid && h < 0.0 {
                [90, 90, 96]
            } else if h < 0.0 {
                [18, 18, 26]
            } else {
                viridis(h / hmax)
            };
        }
    }
    img
}

struct Labels<'a> {
    title: &'a str,
    sub: &'a str,
}

fn overlay_svg(w: u32, h: u32, panels: &[(i32, i32, Labels, [(String, f32); 5], &str)], stats: &str) -> String {
    let mut s = format!("<svg xmlns='http://www.w3.org/2000/svg' width='{w}' height='{h}' viewBox='0 0 {w} {h}'><g font-family='Segoe UI, Arial' fill='#fff'>");
    for (ox, oy, lab, ticks, unit) in panels {
        s += &format!("<rect x='{}' y='{}' width='{}' height='40' fill='#000' fill-opacity='0.55'/>", ox, oy, 330);
        s += &format!("<text x='{}' y='{}' font-size='17' font-weight='bold'>{}</text>", ox + 8, oy + 18, lab.title);
        s += &format!("<text x='{}' y='{}' font-size='12' fill='#cfd6e0'>{}</text>", ox + 8, oy + 34, lab.sub);
        // colourbar ticks (bar drawn into the pixels at panel x 600..610, y 70..230)
        for (txt, f) in ticks {
            let y = oy + 70 + ((1.0 - f) * 160.0) as i32;
            s += &format!("<text x='{}' y='{}' font-size='11' text-anchor='end' stroke='#000' stroke-width='2.5' paint-order='stroke'>{}</text>", ox + 596, y + 4, txt);
        }
        s += &format!("<text x='{}' y='{}' font-size='11' text-anchor='end' fill='#cfd6e0' stroke='#000' stroke-width='2.5' paint-order='stroke'>{}</text>", ox + 626, oy + 60, unit);
    }
    s += &format!("<rect x='0' y='{}' width='{w}' height='26' fill='#05070c' fill-opacity='0.82'/>", h - 26);
    s += &format!("<text x='10' y='{}' font-size='13' fill='#e6ebf2'>{}</text>", h - 8, stats);
    s += "</g></svg>";
    s
}

fn blit_overlay(img: &mut image::RgbaImage, ov: &image::RgbaImage) {
    for (d, s) in img.pixels_mut().zip(ov.pixels()) {
        let a = s[3] as f32 / 255.0;
        if a > 0.0 {
            for c in 0..3 {
                d[c] = (d[c] as f32 * (1.0 - a) + s[c] as f32 * a) as u8;
            }
        }
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let which = args.iter().find(|a| !a.starts_with("--") && args.iter().position(|b| b == *a).map_or(true, |i| i == 0 || !args[i - 1].starts_with("--"))).cloned().unwrap_or("all".into());
    let opt = |name: &str| args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).cloned();
    let scale: f32 = opt("--scale").and_then(|v| v.parse().ok()).unwrap_or(1.0);
    let frames_override: Option<u32> = opt("--frames").and_then(|v| v.parse().ok());
    let png_every: u32 = opt("--png-every").and_then(|v| v.parse().ok()).unwrap_or(10);
    let out_root = opt("--out").unwrap_or("out/liquid_hero".into());
    let debug = !args.iter().any(|a| a == "--no-debug");
    let classic = args.iter().any(|a| a == "--classic");
    let gpu = Gpu::new().expect("gpu");
    println!("adapter {}", gpu.adapter_name);
    let mut r = Renderer::new(&gpu);
    let st = style(classic);
    r.look = st.look.clone();
    if args.iter().any(|a| a == "--no-caustics") { r.look.caustics = 0.0; }
    if args.iter().any(|a| a == "--no-foam") { r.look.foam = 0.0; }
    if args.iter().any(|a| a == "--no-mirror") { r.look.mirror_walls = 0; }
    if args.iter().any(|a| a == "--no-glint") { r.look.glint = 0.0; }
    if let Some(v) = opt("--foam").and_then(|v| v.parse().ok()) { r.look.foam = v; }
    if let Some(v) = opt("--foam-speed").and_then(|v| v.parse().ok()) { r.look.foam_speed = v; }
    if let Some(v) = opt("--blur").and_then(|v| v.parse().ok()) { r.look.blur = v; }
    if let Some(v) = opt("--r0").and_then(|v| v.parse().ok()) { r.look.mean_position_r0 = v; }
    if let Some(v) = opt("--blur-passes").and_then(|v| v.parse().ok()) { r.look.blur_passes = v; }
    let names: Vec<&str> = if which == "all" { hero::names().to_vec() } else { vec![hero::names().iter().find(|n| **n == which).copied().expect("unknown scene")] };
    for name in names {
        let mut sc: SimScene = hero::build(&gpu, name, scale);
        r.liquid_velocity = Some(sc.sys.vel.clone());
        let frames = frames_override.unwrap_or(sc.info.frames);
        let dir = format!("{out_root}/{name}");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let mut gif = GifWriter::new(format!("{dir}/{name}.gif"), 50, 1, 10, 1.0).unwrap();
        let mut dgif = if debug {
            let f = std::fs::File::create(format!("{dir}/{name}_debug.gif")).unwrap();
            let mut e = image::codecs::gif::GifEncoder::new_with_speed(f, 10);
            e.set_repeat(image::codecs::gif::Repeat::Infinite).unwrap();
            Some(e)
        } else {
            None
        };
        let d = sc.sys.cfg.domain();
        let dims = sc.sys.cfg.dims;
        let dx = sc.sys.cfg.dx;
        let ppc = sc.sys.cfg.particles_per_cell;
        let spacing = dx / (ppc as f32).cbrt();
        let cam_b = Cam::new(sc.info.eye, sc.info.target, sc.info.fov, PW, PH);
        let sim_shapes: Vec<SimShape> = sc.sys.cfg.colliders.iter().map(|c| c.shape).collect();
        let mut back = backdrop(&cam_b, &sim_shapes, PW, PH);
        let moving = sc.sys.cfg.colliders.iter().any(|c| c.kinematic);
        let (mut sim_ms, mut render_ms, mut dbg_ms) = (0.0, 0.0, 0.0);
        let rho = sc.sys.cfg.rho_ref();
        let hmax = d[1] * 0.55;
        let pmax = rho * 9.81 * hmax; // Pa, panel scale (clipped above)
        for f in 0..frames {
            let t0 = Instant::now();
            sc.frame();
            gpu.sync();
            let frame_sim = t0.elapsed().as_secs_f64() * 1000.0;
            sim_ms += frame_sim;
            let t1 = Instant::now();
            let mut scene = Scene::new(Camera { eye: sc.info.eye, target: sc.info.target, up: [0.0, 1.0, 0.0], fov_y: sc.info.fov, width: BW, height: BH });
            scene.sun.dir = sc.info.sun_dir;
            scene.sun.intensity = 2.6;
            scene.ground = Some(Ground { height: 0.0, style: GroundStyle::Checker { size: 0.2, a: [0.42, 0.43, 0.45], b: [0.17, 0.18, 0.21] }, haze: 0.02 });
            for (k, c) in sc.sys.cfg.colliders.iter().enumerate() {
                let colour = sc.info.collider_colours.get(k).copied().unwrap_or([0.7; 3]);
                let shape = match c.shape {
                    SimShape::Sphere { center, radius } => Shape::Sphere { centre: center, radius },
                    SimShape::Box { center, half } => Shape::Box { centre: center, half },
                    SimShape::Capsule { a, b, radius } => Shape::Capsule { a, b, radius },
                };
                scene.colliders.push(Collider { shape, colour, reflectivity: 0.1 });
            }
            let mut species = [LiquidSpecies::water(); 4];
            for (k, s) in sc.sys.cfg.species.iter().enumerate() {
                species[k] = if s.name == "water" {
                    LiquidSpecies { absorption: [3.2, 0.85, 0.4], scatter: [0.05, 0.17, 0.22] }
                } else {
                    LiquidSpecies { absorption: s.absorption, scatter: s.colour }
                };
            }
            let liq = LiquidSource {
                field: LiquidField::Particles { buffer: sc.sys.particle_buffer(), count: sc.sys.particle_slots(), spacing },
                box_min: [0.0; 3],
                box_max: d,
                species,
                iso: st.iso,
                ior: 1.33,
                cell: Some(spacing * st.cell_mul),
                kernel: Some(sc.info.kernel),
            };
            let img = r.render(&scene, None, Some(&liq), &RenderOptions { samples: 4, liquid_shadow: 0.5, ..Default::default() });
            gif.add_frame_hdr(&img, BW, BH).unwrap();
            if f % png_every == 0 {
                save_png(format!("{dir}/beauty_{f:03}.png"), &img, BW, BH, 1.0).unwrap();
            }
            render_ms += t1.elapsed().as_secs_f64() * 1000.0;
            if let Some(enc) = dgif.as_mut() {
                let t2 = Instant::now();
                let pos = sc.sys.read_particles();
                let vel = sc.sys.read_velocities();
                let alive = pos.iter().filter(|p| p[3] >= 0.0).count();
                if moving {
                    let shapes: Vec<SimShape> = sc.sys.cfg.colliders.iter().map(|c| c.shape).collect();
                    back = backdrop(&cam_b, &shapes, PW, PH);
                }
                let vmax = 4.5f32;
                let pa = to_u8_panel(&img, BW, BH, PW, PH);
                let pb = panel_speed(&cam_b, &back, &pos, &vel, spacing, vmax);
                let fields = Fields { q: gpu.read::<f32>(&sc.sys.g.q, (dims[0] * dims[1] * dims[2]) as usize), label: sc.sys.read_labels() };
                let dt_sub = sc.info.dt / sc.sys.last_substeps.max(1) as f32;
                let p_scale = rho * dx / dt_sub;
                let pc = panel_pressure(&fields, dims, dims[2] / 2, p_scale, pmax);
                let pd = panel_top(&pos, &fields, dims, dx, hmax);
                let mut full = image::RgbaImage::new(PW * 2, PH * 2);
                for (k, p) in [&pa, &pb, &pc, &pd].into_iter().enumerate() {
                    let (ox, oy) = ((k as u32 % 2) * PW, (k as u32 / 2) * PH);
                    let mut p = p.clone();
                    if k == 1 {
                        gradient_bar(&mut p, 600, 70, 12, 160, turbo);
                    }
                    if k == 2 {
                        gradient_bar(&mut p, 600, 70, 12, 160, viridis);
                    }
                    if k == 3 {
                        gradient_bar(&mut p, 600, 70, 12, 160, viridis);
                    }
                    for y in 0..PH {
                        for x in 0..PW {
                            let c = p[(x + y * PW) as usize];
                            full.put_pixel(ox + x, oy + y, image::Rgba([c[0], c[1], c[2], 255]));
                        }
                    }
                }
                let tk = |vals: [f32; 5], unit: f32, fmt: usize| -> [(String, f32); 5] {
                    let mut o: [(String, f32); 5] = Default::default();
                    for (i, v) in vals.iter().enumerate() {
                        o[i] = (format!("{:.*}", fmt, v * unit), *v);
                    }
                    o
                };
                let f5 = [1.0, 0.75, 0.5, 0.25, 0.0];
                let zsub = format!("mid-depth plane z = {:.2} m, x right, y up, grey = solid", d[2] * 0.5);
                let panels = vec![
                    (0, 0, Labels { title: "Lit render", sub: "mean-position surface, foam, caustics (approx.)" }, Default::default(), ""),
                    (PW as i32, 0, Labels { title: "Particle speed", sub: "every particle, nearest drawn; clipped at the top value" }, tk(f5, vmax, 1), "m/s"),
                    (0, PH as i32, Labels { title: "Pressure slice", sub: &zsub }, tk(f5, pmax / 1000.0, 1), "kPa"),
                    (PW as i32, PH as i32, Labels { title: "Top-down surface height", sub: "highest particle per column, +z up the page, grey = solid", }, tk(f5, hmax, 2), "m"),
                ];
                                let stats = format!(
                    "{}  |  particles {}  ({} per cell)  |  grid {}x{}x{}  dx {:.1} mm  |  sim {:.1} ms/step ({} sub-steps)  |  t {:.2} s  |  RTX 4090 headless",
                    name, alive, ppc, dims[0], dims[1], dims[2], dx * 1000.0, frame_sim / sc.info.steps_per_frame as f64, sc.sys.last_substeps, sc.sys.time
                );
                let svg = overlay_svg(PW * 2, PH * 2, &panels, &stats);
                if let Ok(ov) = nf_report::svg_to_rgba(&svg, 1.0) {
                    blit_overlay(&mut full, &ov);
                }
                if f % png_every == 0 {
                    full.save(format!("{dir}/debug_{f:03}.png")).unwrap();
                }
                enc.encode_frame(image::Frame::from_parts(full, 0, 0, image::Delay::from_numer_denom_ms(50, 1))).unwrap();
                dbg_ms += t2.elapsed().as_secs_f64() * 1000.0;
            }
            if f % 10 == 0 {
                println!("{name} frame {f}: t {:.2} s, slots {}, sim {:.0} ms/frame", sc.sys.time, sc.sys.particle_slots(), frame_sim);
            }
        }
        let n = frames as f64;
        println!(
            "{name}: {frames} frames, {} particles slots, grid {:?}, sim {:.1} ms/frame ({:.2} ms/step), beauty render {:.0} ms/frame, debug {:.0} ms/frame",
            sc.sys.particle_slots(), dims, sim_ms / n, sim_ms / n / sc.info.steps_per_frame as f64, render_ms / n, dbg_ms / n
        );
    }
}

fn to_u8_panel(hdr: &[f32], w: u32, h: u32, pw: u32, ph: u32) -> Vec<[u8; 3]> {
    let im = to_image(hdr, w, h, 1.0);
    let im = image::imageops::resize(&im, pw, ph, image::imageops::FilterType::Triangle);
    im.pixels().map(|p| [p[0], p[1], p[2]]).collect()
}
