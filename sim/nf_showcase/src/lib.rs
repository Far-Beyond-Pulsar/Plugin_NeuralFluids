//! Showcase scenes: gas / smoke / mixing, simulated by `nf_solver` on the GPU and rendered by `nf_render`
//! (volume march with the learned scattering network), headless. Every scene writes a looping GIF, a PNG frame
//! sequence and a 2x3 debug-view GIF (see `debug.rs`). `NOTES.md` has the iteration log.
pub mod colormap;
pub mod debug;
pub mod fields;
pub mod scenes;

use fields::{Axis, DensityMode};
use image::{Delay, Frame, RgbaImage};
use nf_core::Gpu;
use nf_render::{Camera, RenderOptions, Renderer, Scene, SpeciesVolume, VolumeColour, VolumeSettings, VolumeSource};
use nf_solver::fluid::FluidSystem;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

pub enum Look {
    /// one albedo, extinction from the solver's per-cell buffer
    Mono { albedo: [f32; 3] },
    /// per-species albedo/extinction from the species fractions (extinction taken from the solver species)
    Species { albedo: Vec<[f32; 3]> },
}

pub struct SliceSpec {
    pub axis: Axis,
    pub frac: f32,
    pub density: DensityMode,
    /// fixed density colour range (None = auto)
    pub density_range: Option<(f32, f32)>,
    pub density_label: &'static str,
    pub speed_floor: f32,
}

pub struct Show {
    pub name: &'static str,
    pub title: &'static str,
    pub subtitle: &'static str,
    pub fluid: FluidSystem,
    pub dt: f32,
    pub warm_steps: u32,
    pub frames: u32,
    pub steps_per_frame: u32,
    pub fps: u32,
    pub look: Look,
    pub ext_scale: f32,
    /// per solver collider: colour, reflectivity (render side)
    pub collider_style: Vec<([f32; 3], f32)>,
    /// camera eye, target, fov_y as a function of the recording phase 0..1
    pub cam: Box<dyn Fn(f32) -> ([f32; 3], [f32; 3], f32)>,
    pub tweak: Box<dyn Fn(&mut Scene)>,
    pub exposure: f32,
    pub vol: VolumeSettings,
    /// called before every step with the global step index
    pub hook: Option<Box<dyn FnMut(&mut FluidSystem, u32)>>,
    pub slice: SliceSpec,
    pub solver_label: String,
}

#[derive(Clone)]
pub struct Opts {
    pub debug: bool,
    pub quick: bool,
    pub frames: Option<u32>,
    pub warm: Option<u32>,
    pub out: PathBuf,
    pub spp: u32,
}

#[derive(Debug, Default)]
pub struct Report {
    pub name: String,
    pub sim_ms_step: f64,
    pub render_ms: f64,
    pub frames: u32,
    pub files: Vec<String>,
}

fn build_scene(show: &Show, w: u32, h: u32, phase: f32) -> Scene {
    let (eye, target, fov) = (show.cam)(phase);
    let mut sc = Scene::new(Camera { eye, target, up: [0.0, 1.0, 0.0], fov_y: fov, width: w, height: h });
    (show.tweak)(&mut sc);
    for (i, c) in show.fluid.cfg.colliders.iter().enumerate() {
        let (colour, reflectivity) = show.collider_style.get(i).copied().unwrap_or(([0.6, 0.6, 0.62], 0.1));
        let shape = match c.shape {
            nf_solver::domain::Shape::Sphere { center, radius } => nf_render::Shape::Sphere { centre: center, radius },
            nf_solver::domain::Shape::Box { center, half } => nf_render::Shape::Box { centre: center, half },
            nf_solver::domain::Shape::Capsule { a, b, radius } => nf_render::Shape::Capsule { a, b, radius },
        };
        // a collider far outside the domain (a retracted gate) is not drawn
        if matches!(c.shape, nf_solver::domain::Shape::Sphere { center, .. } if center[1] < -10.0) {
            continue;
        }
        sc.colliders.push(nf_render::Collider { shape, colour, reflectivity });
    }
    sc
}

fn render_hdr(r: &mut Renderer, show: &Show, w: u32, h: u32, phase: f32, spp: u32) -> (Vec<f32>, f64) {
    let sc = build_scene(show, w, h, phase);
    let f = &show.fluid;
    let species: [SpeciesVolume; 4] = {
        let mut s = [SpeciesVolume { extinction: 0.0, albedo: [1.0; 3] }; 4];
        if let Look::Species { albedo } = &show.look {
            for (k, sp) in f.cfg.species.iter().enumerate() {
                s[k] = SpeciesVolume { extinction: sp.extinction, albedo: albedo[k] };
            }
        }
        s
    };
    let src = VolumeSource {
        dims: f.cfg.dims,
        origin: [0.0; 3],
        dx: f.cfg.dx,
        extinction: Some(&f.ext),
        colour: match &show.look {
            Look::Mono { albedo } => VolumeColour::Uniform(*albedo),
            Look::Species { .. } => VolumeColour::Species { fractions: &f.c, species },
        },
        extinction_scale: show.ext_scale,
    };
    let mut vs = show.vol.clone();
    if std::env::var_os("NF_NONET").is_some() {
        vs.network = false;
    }
    if let Some(v) = std::env::var("NF_STEP").ok().and_then(|v| v.parse().ok()) {
        vs.step_cells = v;
    }
    let o = RenderOptions { samples: spp, volume: vs, measure: true, ..Default::default() };
    let img = r.render(&sc, Some(&src), None, &o);
    (img, r.last_ms)
}

/// 2x2 box downscale of linear HDR RGBA.
pub fn half_hdr(img: &[f32], w: u32, h: u32) -> Vec<f32> {
    let (ow, oh) = (w / 2, h / 2);
    let mut out = vec![0.0f32; (ow * oh * 4) as usize];
    for y in 0..oh {
        for x in 0..ow {
            for c in 0..4 {
                let g = |dx: u32, dy: u32| img[(((2 * y + dy) * w + 2 * x + dx) * 4 + c) as usize];
                out[((y * ow + x) * 4 + c) as usize] = 0.25 * (g(0, 0) + g(1, 0) + g(0, 1) + g(1, 1));
            }
        }
    }
    out
}

/// Looping GIF writer over 8-bit frames with a little dither noise before the per-frame palette.
pub struct Gif {
    enc: image::codecs::gif::GifEncoder<std::fs::File>,
    delay_ms: u32,
    dither: bool,
    n: u32,
}
impl Gif {
    pub fn new(path: &std::path::Path, fps: u32, quality: i32, dither: bool) -> Gif {
        let _ = std::fs::create_dir_all(path.parent().unwrap());
        let file = std::fs::File::create(path).expect("gif file");
        let mut enc = image::codecs::gif::GifEncoder::new_with_speed(file, quality);
        enc.set_repeat(image::codecs::gif::Repeat::Infinite).unwrap();
        Gif { enc, delay_ms: 1000 / fps.max(1), dither, n: 0 }
    }
    pub fn add(&mut self, img: &RgbaImage) {
        let mut im = img.clone();
        if self.dither {
            let seed = self.n.wrapping_mul(0x9E37_79B9);
            for (i, p) in im.pixels_mut().enumerate() {
                let mut h = (i as u32).wrapping_add(seed).wrapping_mul(0x85EB_CA6B);
                h ^= h >> 13;
                h = h.wrapping_mul(0xC2B2_AE35);
                h ^= h >> 16;
                let a = (h & 0xFF) as f32 / 255.0;
                let b = ((h >> 8) & 0xFF) as f32 / 255.0;
                let n = (a + b - 1.0) * 1.2; // triangular, +-1.2 levels
                for c in 0..3 {
                    p[c] = (p[c] as f32 + n).round().clamp(0.0, 255.0) as u8;
                }
            }
        }
        self.enc.encode_frame(Frame::from_parts(im, 0, 0, Delay::from_numer_denom_ms(self.delay_ms, 1))).expect("gif frame");
        self.n += 1;
    }
}

pub fn run(gpu: &Arc<Gpu>, r: &mut Renderer, show: &mut Show, o: &Opts) -> Report {
    let dir = o.out.join(show.name);
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let frames = o.frames.unwrap_or(show.frames);
    let warm = o.warm.unwrap_or(show.warm_steps);
    let (rw, rh, spp) = if o.quick { (640, 360, 1) } else { (1280, 720, o.spp) };
    let mut rep = Report { name: show.name.into(), frames, ..Default::default() };
    let t_warm = Instant::now();
    let mut gstep = 0u32;
    for _ in 0..warm {
        if let Some(h) = show.hook.as_mut() {
            h(&mut show.fluid, gstep);
        }
        show.fluid.step(show.dt);
        gstep += 1;
    }
    gpu.sync();
    println!("[{}] warm-up {} steps in {:.1} s ({:.2} ms/step incl. CFL readback)", show.name, warm, t_warm.elapsed().as_secs_f64(), t_warm.elapsed().as_secs_f64() * 1e3 / warm.max(1) as f64);

    let mut gif = Gif::new(&dir.join(format!("{}.gif", show.name)), show.fps, 8, true);
    let mut dbg_gif = o.debug.then(|| Gif::new(&dir.join(format!("{}_debug.gif", show.name)), show.fps, 4, true));
    let mut ranges = debug::Ranges::default();
    let (mut sim_total, mut sim_steps, mut render_total) = (0.0f64, 0u32, 0.0f64);
    let pw = debug::PW * 2;
    let ph = debug::PH * 2;
    for f in 0..frames {
        let phase = f as f32 / frames as f32;
        let t0 = Instant::now();
        for _ in 0..show.steps_per_frame {
            if let Some(h) = show.hook.as_mut() {
                h(&mut show.fluid, gstep);
            }
            show.fluid.step(show.dt);
            gstep += 1;
        }
        gpu.sync();
        let step_ms = t0.elapsed().as_secs_f64() * 1e3 / show.steps_per_frame as f64;
        sim_total += step_ms * show.steps_per_frame as f64;
        sim_steps += show.steps_per_frame;

        let (hdr, ms) = render_hdr(r, show, rw, rh, phase, spp);
        render_total += ms;
        let hdr = if rw == 1280 { half_hdr(&hdr, rw, rh) } else { hdr };
        let img = nf_render::to_image(&hdr, 640, 360, show.exposure);
        img.save(dir.join(format!("frame_{:04}.png", f))).unwrap();
        gif.add(&img);

        if let Some(dg) = dbg_gif.as_mut() {
            let (vh, _) = render_hdr(r, show, pw, ph, phase, spp.max(2));
            let vol = nf_render::to_image(&half_hdr(&vh, pw, ph), debug::PW, debug::PH, show.exposure);
            let sl = fields::read_slice(&show.fluid, show.slice.axis, show.slice.frac, show.slice.density);
            ranges.update(&sl, show.slice.density_range, show.slice.speed_floor);
            let st = debug::Stats {
                scene_title: show.title.into(),
                subtitle: show.subtitle.into(),
                grid: show.fluid.cfg.dims,
                solver: show.solver_label.clone(),
                dt: show.dt,
                substeps: show.fluid.last_substeps,
                step_ms,
                render_ms: ms,
                t: show.fluid.time,
                frame: f,
                frames,
                umax: sl.umax,
                div_max: sl.div_max,
                density_label: show.slice.density_label.into(),
                speed_hi_floor: show.slice.speed_floor,
            };
            let dimg = debug::compose(&debug::Inputs { volume: &vol, slice: &sl, ranges: &ranges, stats: &st });
            if f == 0 || f == frames / 2 || f + 1 == frames {
                dimg.save(dir.join(format!("debug_{:04}.png", f))).unwrap();
            }
            dg.add(&dimg);
        }
        if f % 10 == 0 {
            println!("[{}] frame {}/{} step {:.2} ms render {:.1} ms", show.name, f + 1, frames, step_ms, ms);
        }
    }
    rep.sim_ms_step = sim_total / sim_steps.max(1) as f64;
    rep.render_ms = render_total / frames.max(1) as f64;
    rep.files.push(dir.display().to_string());
    rep
}
