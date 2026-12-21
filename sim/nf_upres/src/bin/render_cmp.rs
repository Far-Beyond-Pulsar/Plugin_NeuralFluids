//! Side-by-side renders through nf_render: coarse (trilinear in the renderer) | cubic+conserve | NET | true fine sim.
//! `render_cmp --w nf_upres/weights/x.nfw [--scenes a,b] [--exposure 1.0]`; writes out/nf_upres/sheet_<tag>_<scene>.png
use nf_core::Gpu;
use nf_render::*;
use nf_upres::data::*;
use nf_upres::model::*;
use nf_upres::resample::*;
use image::{imageops, RgbaImage};

fn arg<T: std::str::FromStr>(name: &str, default: T) -> T {
    let a: Vec<String> = std::env::args().collect();
    a.iter().position(|x| x == name).and_then(|i| a.get(i + 1)).and_then(|s| s.parse().ok()).unwrap_or(default)
}

const WIDTH: [f32; 6] = [2.0, 2.0, 2.0, 4.0, 1.0, 3.0];
const EXT: f32 = 6.0;

fn main() {
    let wpath: String = arg("--w", "nf_upres/weights/r2_h8x2.nfw".to_string());
    let tag: String = arg("--tag", std::path::Path::new(&wpath).file_stem().unwrap().to_string_lossy().to_string());
    let list: String = arg("--scenes", "smoke_plume_04,smoke_plume_14,hot_plume_04,vortex_ring_04,vortex_ring_09,wind_pillars_04,rayleigh_taylor_04,gas_pour_04".to_string());
    let frame_from_end: usize = arg("--back", 0);
    let exposure: f32 = arg("--exposure", 1.0);
    let model = Model::load(std::path::Path::new(&wpath)).unwrap();
    let r = model.cfg.r;
    let gpu = Gpu::new().unwrap();
    let mut rend = Renderer::new(&gpu);
    let (w, h) = (480u32, 360u32);
    let n = 128usize;
    for name in list.split(',') {
        let sc = SceneData::read(std::path::Path::new(&format!("out/upres_data/{name}.nfd"))).unwrap();
        let fr = &sc.frames[sc.frames.len() - 1 - frame_from_end];
        let truth = dequant_dens(&fr.dens);
        let vel = dequant_vel(&fr.vel);
        let cv = coarse_view(&truth, &sc.solid, &vel, n, sc.vn, r);
        let cd = cv.cd;
        let mut cub = upsample(&cv.c, cd, r, Kind::CatmullRom);
        shift_to_mean(&mut cub, &cv.c, cd, r);
        conserve(&mut cub, &cv.c, cd, r, Some(&sc.solid));
        let net = model.upscale(&cv.c, cd, &cv.solid, Some(&cv.vel[..]).filter(|_| model.cfg.vel), Some(&sc.solid));
        let wd = WIDTH[sc.family as usize];
        let tgt = [wd * 0.5, wd * if sc.family == 4 { 0.5 } else { 0.45 }, wd * 0.5];
        let az = 0.6f32;
        let dist = wd * if sc.family == 3 { 1.3 } else { 1.35 };
        let eye = [tgt[0] + dist * az.sin(), tgt[1] + 0.1 * wd, tgt[2] - dist * az.cos()];
        let cam = Camera { eye, target: tgt, up: [0.0, 1.0, 0.0], fov_y: 0.65, width: w, height: h };
        let mut scene = Scene::new(cam);
        scene.sun.dir = [0.5, 0.7, -0.4];
        scene.ground = None;
        scene.background = Some([0.04, 0.05, 0.08]);
        let mut imgs: Vec<RgbaImage> = vec![];
        for (field, dims) in [(&cv.c, cd), (&cub, [n; 3]), (&net, [n; 3]), (&truth, [n; 3])] {
            let e: Vec<f32> = field.iter().map(|v| v * EXT).collect();
            let buf = gpu.storage("ext", (e.len() * 4) as u64);
            gpu.upload(&buf, &e);
            let v = VolumeSource {
                dims: [dims[0] as u32, dims[1] as u32, dims[2] as u32],
                origin: [0.0; 3],
                dx: wd / dims[0] as f32,
                extinction: Some(&buf),
                colour: VolumeColour::Uniform([0.92; 3]),
                extinction_scale: 1.0,
            };
            let o = RenderOptions { samples: 4, ..Default::default() };
            let hdr = rend.render(&scene, Some(&v), None, &o);
            imgs.push(to_image(&hdr, w, h, exposure));
        }
        // row 1 full, row 2 2x zoom of the central half of each, row 3 |render - truth| x4 for coarse / cubic / NET
        let mut sheet = RgbaImage::new(w * 4, h * 3);
        for (i, im) in imgs.iter().enumerate() {
            imageops::replace(&mut sheet, im, (i as u32 * w) as i64, 0);
            let c = imageops::crop_imm(im, w / 4, h / 4, w / 2, h / 2).to_image();
            let z = imageops::resize(&c, w, h, imageops::FilterType::Nearest);
            imageops::replace(&mut sheet, &z, (i as u32 * w) as i64, h as i64);
        }
        for i in 0..3 {
            let mut d = RgbaImage::new(w, h);
            for y in 0..h {
                for x in 0..w {
                    let (a, b) = (imgs[i].get_pixel(x, y), imgs[3].get_pixel(x, y));
                    let v: Vec<u8> = (0..3).map(|c| (((a[c] as i32 - b[c] as i32).abs() * 4).min(255)) as u8).collect();
                    d.put_pixel(x, y, image::Rgba([v[0], v[1], v[2], 255]));
                }
            }
            imageops::replace(&mut sheet, &d, (i as u32 * w) as i64, 2 * h as i64);
        }
        let path = format!("out/nf_upres/sheet_{tag}_{name}.png");
        sheet.save(&path).unwrap();
        // image-space error of each against the true render (mean abs, 8-bit)
        let mad = |a: &RgbaImage| -> f64 { a.pixels().zip(imgs[3].pixels()).map(|(p, q)| (0..3).map(|c| (p[c] as f64 - q[c] as f64).abs()).sum::<f64>() / 3.0).sum::<f64>() / (w * h) as f64 };
        println!("{path}: mean |render - truth| (8-bit): coarse {:.3}, cubic {:.3}, NET {:.3}", mad(&imgs[0]), mad(&imgs[1]), mad(&imgs[2]), );
    }
}
