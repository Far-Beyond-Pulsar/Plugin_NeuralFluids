//! README assets from the showcase / hero outputs: small looping GIFs (480x270 beauty, 800x450 debug) with a local palette per
//! frame (NeuQuant) and frame differencing against what the viewer already sees (unchanged pixels are transparent), debug stills.
//!   assets anim | debuggifs | stills | all       (from anywhere; paths are relative to sim/)
use color_quant::NeuQuant;
use gif::{DisposalMethod, Encoder, Frame, Repeat};
use image::codecs::gif::GifDecoder;
use image::{imageops, AnimationDecoder, RgbaImage};
use std::fs::File;
use std::io::BufReader;
use std::path::{Path, PathBuf};

fn sim() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("..")
}

#[derive(Clone, Copy, Debug)]
struct Params {
    /// keep every `stride`-th frame (delay multiplied)
    stride: usize,
    colors: usize,
    /// per-channel difference up to which a pixel counts as unchanged
    thr: i32,
    sample: i32,
}

/// Encode `frames` (all the same size) to a looping GIF; returns the byte size.
fn encode(path: &Path, frames: &[RgbaImage], delay_cs: u16, p: Params) -> u64 {
    let (w, h) = frames[0].dimensions();
    let file = File::create(path).unwrap();
    let mut enc = Encoder::new(std::io::BufWriter::new(file), w as u16, h as u16, &[]).unwrap();
    enc.set_repeat(Repeat::Infinite).unwrap();
    let mut canvas: Vec<[u8; 3]> = vec![[0; 3]; (w * h) as usize];
    let used: Vec<&RgbaImage> = frames.iter().step_by(p.stride).collect();
    for (fi, img) in used.iter().enumerate() {
        let raw = img.as_raw();
        // changed pixels and their bounding box
        let mut changed = vec![false; (w * h) as usize];
        let (mut x0, mut y0, mut x1, mut y1) = (w, h, 0u32, 0u32);
        for y in 0..h {
            for x in 0..w {
                let i = (y * w + x) as usize;
                let (r, g, b) = (raw[i * 4] as i32, raw[i * 4 + 1] as i32, raw[i * 4 + 2] as i32);
                let c = canvas[i];
                let ch = fi == 0 || (r - c[0] as i32).abs() > p.thr || (g - c[1] as i32).abs() > p.thr || (b - c[2] as i32).abs() > p.thr;
                if ch {
                    changed[i] = true;
                    x0 = x0.min(x);
                    y0 = y0.min(y);
                    x1 = x1.max(x);
                    y1 = y1.max(y);
                }
            }
        }
        let delay = delay_cs * p.stride as u16;
        if x1 < x0 {
            // nothing changed: a 1x1 transparent frame keeps the timing
            let mut f = Frame { width: 1, height: 1, buffer: std::borrow::Cow::Owned(vec![0]), palette: Some(vec![0, 0, 0]), transparent: Some(0), delay, dispose: DisposalMethod::Keep, ..Frame::default() };
            f.left = 0;
            f.top = 0;
            enc.write_frame(&f).unwrap();
            continue;
        }
        let (bw, bh) = (x1 - x0 + 1, y1 - y0 + 1);
        // train on the changed pixels
        let mut train: Vec<u8> = vec![];
        for y in y0..=y1 {
            for x in x0..=x1 {
                let i = (y * w + x) as usize;
                if changed[i] {
                    train.extend_from_slice(&[raw[i * 4], raw[i * 4 + 1], raw[i * 4 + 2], 255]);
                }
            }
        }
        while train.len() < 4 * 2048 {
            let n = train.len();
            let copy: Vec<u8> = train[..n.min(4 * 2048 - n)].to_vec();
            train.extend_from_slice(&copy);
        }
        let nq = NeuQuant::new(p.sample, p.colors.min(255), &train);
        let cmap = nq.color_map_rgb();
        let nc = cmap.len() / 3;
        let tidx = nc as u8; // transparent index follows the colours
        let mut palette = cmap.clone();
        palette.extend_from_slice(&[0, 0, 0]);
        let mut buf = Vec::with_capacity((bw * bh) as usize);
        for y in y0..=y1 {
            for x in x0..=x1 {
                let i = (y * w + x) as usize;
                if changed[i] {
                    let k = nq.index_of(&[raw[i * 4], raw[i * 4 + 1], raw[i * 4 + 2], 255]);
                    buf.push(k as u8);
                    canvas[i] = [cmap[k * 3], cmap[k * 3 + 1], cmap[k * 3 + 2]];
                } else {
                    buf.push(tidx);
                }
            }
        }
        let f = Frame { width: bw as u16, height: bh as u16, left: x0 as u16, top: y0 as u16, buffer: std::borrow::Cow::Owned(buf), palette: Some(palette), transparent: Some(tidx), delay, dispose: DisposalMethod::Keep, ..Frame::default() };
        enc.write_frame(&f).unwrap();
    }
    drop(enc);
    std::fs::metadata(path).unwrap().len()
}

/// Encode with progressively cheaper parameters until the file is at most `limit` bytes.
fn encode_fit(path: &Path, frames: &[RgbaImage], delay_cs: u16, limit: u64, tries: &[Params]) -> (u64, Params) {
    let mut last = (0, tries[0]);
    for p in tries {
        let size = encode(path, frames, delay_cs, *p);
        last = (size, *p);
        if size <= limit {
            break;
        }
    }
    last
}

fn resize(img: &RgbaImage, w: u32, h: u32) -> RgbaImage {
    imageops::resize(img, w, h, imageops::FilterType::Lanczos3)
}

/// Fit into w x h keeping the aspect, padded with the top-left pixel colour.
fn fit_pad(img: &RgbaImage, w: u32, h: u32) -> RgbaImage {
    let (iw, ih) = img.dimensions();
    let s = (w as f32 / iw as f32).min(h as f32 / ih as f32);
    let (nw, nh) = (((iw as f32 * s).round() as u32).min(w), ((ih as f32 * s).round() as u32).min(h));
    let small = resize(img, nw, nh);
    if (nw, nh) == (w, h) {
        return small;
    }
    let bg = *img.get_pixel(0, 0);
    let mut out = RgbaImage::from_pixel(w, h, bg);
    imageops::replace(&mut out, &small, ((w - nw) / 2) as i64, ((h - nh) / 2) as i64);
    out
}

fn decode_gif(path: &Path, f: &mut dyn FnMut(RgbaImage)) -> u16 {
    let dec = GifDecoder::new(BufReader::new(File::open(path).unwrap())).unwrap();
    let mut delay = 4u16;
    for (i, fr) in dec.into_frames().enumerate() {
        let fr = fr.unwrap();
        if i == 0 {
            let (n, d) = fr.delay().numer_denom_ms();
            delay = ((n as f32 / d as f32) / 10.0).round().max(2.0) as u16;
        }
        f(fr.into_buffer());
    }
    delay
}

const LIMIT: u64 = 2_500_000;

fn tries_beauty() -> Vec<Params> {
    let mut v = vec![];
    for (stride, colors, thr) in [(1, 255, 3), (1, 200, 5), (1, 160, 6), (1, 128, 8), (1, 96, 10), (1, 64, 12), (1, 48, 16), (2, 255, 4), (2, 192, 6), (2, 128, 8), (2, 96, 10), (3, 128, 8), (3, 96, 10), (4, 96, 10)] {
        v.push(Params { stride, colors, thr, sample: 2 });
    }
    v
}

fn tries_debug() -> Vec<Params> {
    let mut v = vec![];
    for (stride, colors, thr) in [(1, 255, 3), (1, 200, 5), (1, 160, 6), (2, 255, 4), (2, 192, 6), (2, 128, 8), (3, 128, 8), (3, 96, 10), (4, 96, 10)] {
        v.push(Params { stride, colors, thr, sample: 2 });
    }
    v
}

fn job_anim(name: &str, out: &Path) -> String {
    let root = sim().join("out");
    let (frames, delay): (Vec<RgbaImage>, u16) = if root.join("showcase").join(name).is_dir() {
        let dir = root.join("showcase").join(name);
        let mut files: Vec<PathBuf> = std::fs::read_dir(&dir).unwrap().filter_map(|e| e.ok().map(|e| e.path())).filter(|p| p.file_name().unwrap().to_string_lossy().starts_with("frame_") && p.extension().map_or(false, |x| x == "png")).collect();
        files.sort();
        let mut delay = 4;
        let dec = GifDecoder::new(BufReader::new(File::open(dir.join(format!("{name}.gif"))).unwrap())).unwrap();
        if let Some(Ok(f)) = dec.into_frames().next() {
            let (n, d) = f.delay().numer_denom_ms();
            delay = ((n as f32 / d as f32) / 10.0).round().max(2.0) as u16;
        }
        (files.iter().map(|f| resize(&image::open(f).unwrap().to_rgba8(), 480, 270)).collect(), delay)
    } else {
        let mut v = vec![];
        let d = decode_gif(&root.join("liquid_hero").join(name).join(format!("{name}.gif")), &mut |img| v.push(resize(&img, 480, 270)));
        (v, d)
    };
    let path = out.join(format!("{name}.gif"));
    let (size, p) = encode_fit(&path, &frames, delay, LIMIT, &tries_beauty());
    format!("{name}: {} source frames, {:?} -> {:.2} MB", frames.len(), p, size as f64 / 1e6)
}

fn job_debug_gif(name: &str, out: &Path) -> String {
    let root = sim().join("out");
    let src = if root.join("showcase").join(name).is_dir() { root.join("showcase").join(name).join(format!("{name}_debug.gif")) } else { root.join("liquid_hero").join(name).join(format!("{name}_debug.gif")) };
    let mut frames = vec![];
    let delay = decode_gif(&src, &mut |img| frames.push(fit_pad(&img, 800, 450)));
    let path = out.join(format!("{name}_debug.gif"));
    let (size, p) = encode_fit(&path, &frames, delay, 6_000_000, &tries_debug());
    format!("{name}_debug: {} source frames, {:?} -> {:.2} MB", frames.len(), p, size as f64 / 1e6)
}

fn run_jobs(jobs: Vec<Box<dyn FnOnce() -> String + Send>>) {
    let jobs = std::sync::Mutex::new(jobs);
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get()).min(8);
    std::thread::scope(|s| {
        for _ in 0..threads {
            s.spawn(|| loop {
                let job = jobs.lock().unwrap().pop();
                match job {
                    Some(j) => eprintln!("{}", j()),
                    None => break,
                }
            });
        }
    });
}

const GAS: [&str; 7] = ["plume_sphere", "hot_plume_box", "rayleigh_taylor", "gas_pour", "pillar_wind", "vortex_rings", "sphere_wake"];
const LIQ: [&str; 7] = ["hero_ball_splash", "hero_dam_pillars_ramp", "hero_grate_pour", "hero_waterfall_rocks", "hero_slosh_tank", "hero_wave_column", "hero_layers"];

fn main() {
    let cmd = std::env::args().nth(1).unwrap_or_else(|| "all".into());
    let images = sim().join("docs/images");
    let (anim, debug) = (images.join("anim"), images.join("debug"));
    std::fs::create_dir_all(&anim).unwrap();
    std::fs::create_dir_all(&debug).unwrap();
    if cmd == "anim" || cmd == "all" {
        let mut jobs: Vec<Box<dyn FnOnce() -> String + Send>> = vec![];
        for n in GAS.iter().chain(LIQ.iter()) {
            let (n, a) = (n.to_string(), anim.clone());
            jobs.push(Box::new(move || job_anim(&n, &a)));
        }
        run_jobs(jobs);
    }
    if cmd == "debuggifs" || cmd == "all" {
        let mut jobs: Vec<Box<dyn FnOnce() -> String + Send>> = vec![];
        for n in ["rayleigh_taylor", "hero_waterfall_rocks", "hero_ball_splash"] {
            let (n, a) = (n.to_string(), anim.clone());
            jobs.push(Box::new(move || job_debug_gif(&n, &a)));
        }
        run_jobs(jobs);
    }
    if cmd == "stills" || cmd == "all" {
        // two stills per scene: arguments `scene:still,still` are read from sim/docs/images/stills.txt (written by hand after looking)
        let list = std::fs::read_to_string(images.join("stills.txt")).unwrap_or_default();
        for line in list.lines().filter(|l| !l.trim().is_empty() && !l.starts_with('#')) {
            let (scene, rest) = line.split_once(':').unwrap();
            for st in rest.split(',') {
                let st = st.trim();
                let dir = if sim().join("out/showcase").join(scene).is_dir() { sim().join("out/showcase").join(scene) } else { sim().join("out/liquid_hero").join(scene) };
                let img = image::open(dir.join(format!("debug_{st}.png"))).unwrap().to_rgba8();
                let out = fit_pad(&img, 960, 540);
                out.save(debug.join(format!("{scene}_debug_{st}.png"))).unwrap();
            }
        }
    }
}
