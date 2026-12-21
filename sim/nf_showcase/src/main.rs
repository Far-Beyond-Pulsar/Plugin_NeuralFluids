use nf_core::Gpu;
use nf_render::Renderer;
use nf_showcase::{run, scenes, Opts};

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut names = vec![];
    let mut o = Opts { debug: false, quick: false, frames: None, warm: None, out: std::path::PathBuf::from(concat!(env!("CARGO_MANIFEST_DIR"), "/../out/showcase")), spp: 2 };
    let mut res = 128u32;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--debug" => o.debug = true,
            "--quick" => o.quick = true,
            "--frames" => {
                i += 1;
                o.frames = args[i].parse().ok();
            }
            "--warm" => {
                i += 1;
                o.warm = args[i].parse().ok();
            }
            "--res" => {
                i += 1;
                res = args[i].parse().unwrap();
            }
            "--spp" => {
                i += 1;
                o.spp = args[i].parse().unwrap();
            }
            "--out" => {
                i += 1;
                o.out = args[i].clone().into();
            }
            "all" => names.extend(scenes::NAMES.iter().map(|s| s.to_string())),
            n => names.push(n.to_string()),
        }
        i += 1;
    }
    if args.first().map(String::as_str) == Some("gifframe") {
        gifframe(&args[1], args[2].parse().unwrap(), &args[3]);
        return;
    }
    if args.first().map(String::as_str) == Some("sheet") {
        sheet(&o.out, &args[1]);
        return;
    }
    let gpu = Gpu::new().expect("gpu");
    println!("adapter {}", gpu.adapter_name);
    let mut r = Renderer::new(&gpu);
    let mut reports = vec![];
    for n in &names {
        let Some(mut show) = scenes::build(&gpu, n, res) else {
            eprintln!("unknown scene {n}");
            continue;
        };
        reports.push(run(&gpu, &mut r, &mut show, &o));
    }
    println!("\nscene                 frames  sim ms/step  render ms/frame");
    for r in &reports {
        println!("{:<20} {:>6} {:>12.2} {:>15.1}", r.name, r.frames, r.sim_ms_step, r.render_ms);
    }
}

/// `sheet <scene>`: a 4x3 contact sheet of evenly spaced frames, written to `<out>/<scene>/sheet.png`.
fn sheet(out: &std::path::Path, name: &str) {
    let dir = out.join(name);
    let mut files: Vec<_> = std::fs::read_dir(&dir).unwrap().filter_map(|e| e.ok()).map(|e| e.path()).filter(|p| p.file_name().unwrap().to_string_lossy().starts_with("frame_")).collect();
    files.sort();
    let (cols, rows) = (4u32, 3u32);
    let n = (cols * rows) as usize;
    let mut sheet = image::RgbaImage::new(cols * 480, rows * 270);
    for i in 0..n {
        let f = &files[(i * (files.len() - 1)) / (n - 1)];
        let img = image::open(f).unwrap().to_rgba8();
        let img = image::imageops::resize(&img, 480, 270, image::imageops::FilterType::Triangle);
        image::imageops::overlay(&mut sheet, &img, ((i as u32 % cols) * 480) as i64, ((i as u32 / cols) * 270) as i64);
    }
    sheet.save(dir.join("sheet.png")).unwrap();
}

/// `gifframe <gif> <n> <png>`: decode frame n of a GIF (checks the palette quantisation by eye).
fn gifframe(path: &str, n: usize, out: &str) {
    use image::AnimationDecoder;
    let f = std::fs::File::open(path).unwrap();
    let dec = image::codecs::gif::GifDecoder::new(std::io::BufReader::new(f)).unwrap();
    let fr = dec.into_frames().nth(n).unwrap().unwrap();
    fr.into_buffer().save(out).unwrap();
}
