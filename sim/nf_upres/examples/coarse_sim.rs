//! A REAL coarse simulation (n = 128/r) of a held-out plume scene upscaled by the net, against the 128^3 simulation of the
//! same scene (not the box-filtered one the net was trained on): the domain gap test.
//! `coarse_sim <weights.nfw> <family 0|1> <seed> ...`
use image::{imageops, RgbaImage};
use nf_core::Gpu;
use nf_render::*;
use nf_upres::data::*;
use nf_upres::metrics::*;
use nf_upres::model::*;
use nf_upres::resample::*;
use nf_upres::scenegen::*;

fn sim(gpu: &std::sync::Arc<Gpu>, fam: u32, seed: u32, n: u32) -> (Vec<f32>, Vec<u8>, Vec<f32>) {
    let mut sc = plume_n(gpu, seed, fam == 1, n);
    for _ in 0..sc.steps {
        sc.sys.step(sc.dt);
    }
    let d: Vec<f32> = sc.sys.read_species().iter().map(|c| c[0]).collect();
    let solid: Vec<u8> = sc.sys.read_labels().iter().map(|&l| (l == 2) as u8).collect();
    let [u, v, w] = sc.sys.read_velocity();
    let cv = centre_velocity(&u, &v, &w, [n as usize; 3]);
    (d, solid, [cv[0].clone(), cv[1].clone(), cv[2].clone()].concat())
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let model = Model::load(std::path::Path::new(&a[1])).unwrap();
    let tag = std::path::Path::new(&a[1]).file_stem().unwrap().to_string_lossy().to_string();
    let fam: u32 = a[2].parse().unwrap();
    let r = model.cfg.r;
    let gpu = Gpu::new().unwrap();
    let mut rend = Renderer::new(&gpu);
    let (w, h) = (480u32, 360u32);
    for s in &a[3..] {
        let seed: u32 = s.parse().unwrap();
        let (truth, solid_f, _) = sim(&gpu, fam, seed, 128);
        let nc = 128 / r;
        let (c, solid_c, velc) = sim(&gpu, fam, seed, nc as u32);
        let cd = [nc; 3];
        let sc: Vec<f32> = solid_c.iter().map(|&v| v as f32).collect();
        let mut cub = upsample(&c, cd, r, Kind::CatmullRom);
        shift_to_mean(&mut cub, &c, cd, r);
        conserve(&mut cub, &c, cd, r, Some(&solid_f));
        let net = model.upscale(&c, cd, &sc, Some(&velc[..]).filter(|_| model.cfg.vel), Some(&solid_f));
        let (ec, en) = (errors(&cub, &truth, 128), errors(&net, &truth, 128));
        // reference: what the same net does with the box-filtered truth (the training-style input)
        let cb = box_down(&truth, [128; 3], r);
        let scb = box_down(&solid_f.iter().map(|&v| v as f32).collect::<Vec<_>>(), [128; 3], r);
        let net_b = model.upscale(&cb, cd, &scb, None, Some(&solid_f)); // velocity-free models only
        let mut cub_b = upsample(&cb, cd, r, Kind::CatmullRom);
        shift_to_mean(&mut cub_b, &cb, cd, r);
        conserve(&mut cub_b, &cb, cd, r, Some(&solid_f));
        let (ebc, ebn) = if model.cfg.vel { (errors(&cub_b, &truth, 128), errors(&cub_b, &truth, 128)) } else { (errors(&cub_b, &truth, 128), errors(&net_b, &truth, 128)) };
        println!(
            "fam {fam} seed {seed}: REAL {nc}^3 sim -> {}^3 vs 128^3 sim: L1 cubic+c {:.3e}, NET {:.3e}; RMSE {:.3e} / {:.3e}; coarse-sim trilinear itself would be compared at {nc}^3. Box-filtered-truth input: L1 cubic+c {:.3e}, NET {:.3e}",
            128, ec.l1, en.l1, ec.rmse, en.rmse, ebc.l1, ebn.l1
        );
        let wd = 2.0f32;
        let tgt = [wd * 0.5, wd * 0.45, wd * 0.5];
        let eye = [tgt[0] + 1.35 * wd * 0.6f32.sin(), tgt[1] + 0.1 * wd, tgt[2] - 1.35 * wd * 0.6f32.cos()];
        let cam = Camera { eye, target: tgt, up: [0.0, 1.0, 0.0], fov_y: 0.65, width: w, height: h };
        let mut scene = Scene::new(cam);
        scene.sun.dir = [0.5, 0.7, -0.4];
        scene.ground = None;
        scene.background = Some([0.04, 0.05, 0.08]);
        let mut sheet = RgbaImage::new(w * 4, h);
        for (i, (field, dm)) in [(&c, nc), (&cub, 128), (&net, 128), (&truth, 128)].into_iter().enumerate() {
            let e: Vec<f32> = field.iter().map(|v| v * 6.0).collect();
            let buf = gpu.storage("ext", (e.len() * 4) as u64);
            gpu.upload(&buf, &e);
            let v = VolumeSource { dims: [dm as u32; 3], origin: [0.0; 3], dx: wd / dm as f32, extinction: Some(&buf), colour: VolumeColour::Uniform([0.92; 3]), extinction_scale: 1.0 };
            let hdr = rend.render(&scene, Some(&v), None, &RenderOptions { samples: 4, ..Default::default() });
            imageops::replace(&mut sheet, &to_image(&hdr, w, h, 1.0), (i as u32 * w) as i64, 0);
        }
        sheet.save(format!("out/nf_upres/coarsesim_{tag}_f{fam}_s{seed}.png")).unwrap();
    }
}
