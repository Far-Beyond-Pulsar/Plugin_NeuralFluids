//! Round-2 evaluation: `upres_eval_pairs <weights.nfw> [pair_dir] [mode] [render_family_filter]`
//! A: held-out nudged pairs; B: REAL coarse free run vs INDEPENDENT free fine run (distribution metrics + render sheet);
//! C: temporal stability (flicker) over the last steps of the real coarse run.
use image::{imageops, RgbaImage};
use nf_core::Gpu;
use nf_render::*;
use nf_upres::data::*;
use nf_upres::metrics::*;
use nf_upres::model::*;
use nf_upres::resample::*;
use nf_upres::scenegen::*;
use std::fmt::Write;

fn l1(a: &[f32], b: &[f32]) -> f64 {
    a.iter().zip(b).map(|(x, y)| (x - y).abs() as f64).sum::<f64>() / a.len() as f64
}
fn cubic(c: &[f32], cd: [usize; 3], r: usize, solid: &[u8]) -> Vec<f32> {
    let mut f = upsample(c, cd, r, Kind::CatmullRom);
    shift_to_mean(&mut f, c, cd, r);
    conserve(&mut f, c, cd, r, Some(solid));
    f
}
fn gradmag(f: &[f32], n: usize) -> Vec<f32> {
    let g = |x: usize, y: usize, z: usize| f[x + n * (y + n * z)];
    let mut o = vec![0.0; f.len()];
    for z in 1..n - 1 {
        for y in 1..n - 1 {
            for x in 1..n - 1 {
                let dx = g(x + 1, y, z) - g(x - 1, y, z);
                let dy = g(x, y + 1, z) - g(x, y - 1, z);
                let dz = g(x, y, z + 1) - g(x, y, z - 1);
                o[x + n * (y + n * z)] = 0.5 * (dx * dx + dy * dy + dz * dz).sqrt();
            }
        }
    }
    o
}
/// normalised histogram of gradient magnitude over voxels with a non-negligible neighbourhood, 12 log bins 1e-4 .. 1
fn grad_hist(f: &[f32], n: usize) -> [f64; 12] {
    let g = gradmag(f, n);
    let mut h = [0.0f64; 12];
    let mut tot = 0.0f64;
    for &v in &g {
        if v > 1e-4 {
            let b = (((v.log10() + 4.0) * 3.0) as usize).min(11);
            h[b] += 1.0;
            tot += 1.0;
        }
    }
    h.iter_mut().for_each(|x| *x /= tot.max(1.0));
    h
}
fn slope(e: &[f64], k0: usize, k1: usize) -> f64 {
    let pts: Vec<(f64, f64)> = (k0..=k1).filter(|&k| e[k] > 0.0).map(|k| ((k as f64).ln(), e[k].ln())).collect();
    let n = pts.len() as f64;
    let (sx, sy) = pts.iter().fold((0.0, 0.0), |a, p| (a.0 + p.0, a.1 + p.1));
    let (sxx, sxy) = pts.iter().fold((0.0, 0.0), |a, p| (a.0 + p.0 * p.0, a.1 + p.0 * p.1));
    (n * sxy - sx * sy) / (n * sxx - sx * sx)
}

struct Run {
    dens: Vec<f32>,
    vel: Vec<f32>,
    solid: Vec<u8>,
}
fn run_sim(gpu: &std::sync::Arc<Gpu>, fam: u32, seed: u32, n: u32, record_last: u32) -> (Run, Vec<(Vec<f32>, Vec<f32>)>) {
    let mut sc = build_n(gpu, fam, seed, n);
    let mut hist = vec![];
    for s in 0..sc.steps {
        sc.sys.step(sc.dt);
        if s + record_last >= sc.steps && record_last > 1 {
            let d: Vec<f32> = sc.sys.read_species().iter().map(|c| c[0]).collect();
            let [u, v, w] = sc.sys.read_velocity();
            hist.push((d, centre_velocity(&u, &v, &w, [n as usize; 3]).concat()));
        }
    }
    let d: Vec<f32> = sc.sys.read_species().iter().map(|c| c[0]).collect();
    let solid: Vec<u8> = sc.sys.read_labels().iter().map(|&l| (l == 2) as u8).collect();
    let [u, v, w] = sc.sys.read_velocity();
    let vel = centre_velocity(&u, &v, &w, [n as usize; 3]).concat();
    (Run { dens: d, vel, solid }, hist)
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let wpath = std::path::Path::new(&a[1]);
    let model = Model::load(wpath).unwrap();
    let tag = wpath.file_stem().unwrap().to_string_lossy().to_string();
    let dir = a.get(2).cloned().unwrap_or("out/upres_pairs".into());
    let mode: u32 = a.get(3).and_then(|s| s.parse().ok()).unwrap_or(0);
    let r = model.cfg.r;
    let nc = 128 / r;
    let cd = [nc; 3];
    let mut md = String::new();
    writeln!(md, "# eval2 {tag} (r={r}, params {}, vel input {})\n", model.cfg.params(), model.cfg.vel).unwrap();

    // ---- A: nudged pairs
    writeln!(md, "## A. Held-out nudged pairs (mode {mode})\n\n| scene | frames | L1 cubic+c | L1 NET | change | gradL1 cubic | gradL1 NET |\n|---|---|---|---|---|---|---|").unwrap();
    let (mut tc, mut tn, mut tgc, mut tgn, mut nfr) = (0.0, 0.0, 0.0, 0.0, 0);
    let mut fam_acc: std::collections::BTreeMap<u32, (f64, f64, usize)> = Default::default();
    for f in list_pair_files(std::path::Path::new(&dir), r, mode) {
        let pd = PairData::read(&f).unwrap();
        if !is_validation(pd.seed) {
            continue;
        }
        let sf: Vec<f32> = pd.solid.iter().map(|&v| v as f32).collect();
        let sc = box_down(&sf, [pd.n; 3], r);
        let (mut sc_c, mut sc_n, mut gc, mut gn) = (0.0, 0.0, 0.0, 0.0);
        for fr in &pd.frames {
            let c = dequant_dens(&fr.c_dens);
            let vel = dequant_vel(&fr.c_vel);
            let t = dequant_dens(&fr.hi);
            let cb = cubic(&c, cd, r, &pd.solid);
            let nt = model.upscale(&c, cd, &sc, Some(&vel[..]).filter(|_| model.cfg.vel), Some(&pd.solid));
            let (ec, en) = (errors(&cb, &t, pd.n), errors(&nt, &t, pd.n));
            sc_c += ec.l1;
            sc_n += en.l1;
            gc += ec.grad_l1;
            gn += en.grad_l1;
        }
        let k = pd.frames.len() as f64;
        writeln!(md, "| {}_{:02} | {} | {:.3e} | {:.3e} | {:+.1} % | {:.3e} | {:.3e} |", FAMILIES[pd.family as usize], pd.seed, pd.frames.len(), sc_c / k, sc_n / k, 100.0 * (sc_n / sc_c - 1.0), gc / k, gn / k).unwrap();
        tc += sc_c;
        tn += sc_n;
        tgc += gc;
        tgn += gn;
        nfr += pd.frames.len();
        let e = fam_acc.entry(pd.family).or_default();
        e.0 += sc_c;
        e.1 += sc_n;
        e.2 += pd.frames.len();
    }
    let k = nfr as f64;
    writeln!(md, "| **all** | {nfr} | {:.3e} | {:.3e} | **{:+.1} %** | {:.3e} | {:.3e} |\n", tc / k, tn / k, 100.0 * (tn / tc - 1.0), tgc / k, tgn / k).unwrap();
    for (f, (c, n, m)) in &fam_acc {
        writeln!(md, "- {}: NET vs cubic L1 {:+.1} % ({} frames)", FAMILIES[*f as usize], 100.0 * (n / c - 1.0), m).unwrap();
    }
    println!("{md}");

    // ---- B + C: real coarse free run vs independent fine free run
    let gpu = Gpu::new().unwrap();
    let mut rend = Renderer::new(&gpu);
    let (w, h) = (480u32, 360u32);
    writeln!(md, "\n## B. Real {nc}^3 free run -> 128^3 vs INDEPENDENT 128^3 free run (distribution metrics, final frame)\n").unwrap();
    writeln!(md, "Band = energy of the density power spectrum in shells above the coarse Nyquist (k > {}), as a fraction of the true value; slope = log-log fit over k = {}..64 (true slope in the last column); gradient histogram distance = L1 between 12-bin normalised |grad| histograms (0 = identical, 2 = disjoint).\n", nc / 2, nc / 4).unwrap();
    writeln!(md, "| scene | band cubic | band NET | band true (abs) | slope cubic | slope NET | slope true | histdist cubic | histdist NET | mean pointwise L1 cubic | NET |\n|---|---|---|---|---|---|---|---|---|---|---|").unwrap();
    let mut acc = [0.0f64; 8];
    let mut cnt = 0;
    let mut flick = String::new();
    writeln!(flick, "\n## C. Temporal stability (last 10 steps of the real coarse run)\n\nF(x) = mean over consecutive steps of mean|x(t+1) - x(t)| over the 128^3 volume. `excess` = F(NET)/F(cubic): above 1 the net adds change that the coarse field does not have (shimmer). `detail flicker` = F(NET - cubic) / F(cubic): how fast the net's added detail changes relative to the coarse change.\n\n| scene | F cubic | F NET | excess | detail flicker |\n|---|---|---|---|---|").unwrap();
    let (mut fe, mut fd, mut fcnt) = (0.0, 0.0, 0);
    let only_fam: Option<u32> = a.get(4).and_then(|s| s.parse().ok());
    let mut seen = std::collections::BTreeMap::<u32, u32>::new();
    for f in list_pair_files(std::path::Path::new(&dir), r, mode) {
        let pd = PairData::read(&f).unwrap();
        if !is_validation(pd.seed) || only_fam.map_or(false, |x| x != pd.family) {
            continue;
        }
        // 3 val scenes per family keeps it quick
        let c = seen.entry(pd.family).or_default();
        if *c >= 3 {
            continue;
        }
        *c += 1;
        let (fam, seed) = (pd.family, pd.seed);
        let name = format!("{}_{:02}", FAMILIES[fam as usize], seed);
        let (truth, _) = run_sim(&gpu, fam, seed, 128, 0);
        let (co, hist) = run_sim(&gpu, fam, seed, nc as u32, 10);
        let sfm: Vec<f32> = co.solid.iter().map(|&v| v as f32).collect(); // coarse solid mask at nc
        let sfine: Vec<f32> = truth.solid.iter().map(|&v| v as f32).collect();
        let scb = box_down(&sfine, [128; 3], r);
        let _ = sfm;
        let up = |c: &[f32], v: &[f32]| model.upscale(c, cd, &scb, Some(&v[..]).filter(|_| model.cfg.vel), Some(&truth.solid));
        let cub = cubic(&co.dens, cd, r, &truth.solid);
        let net = up(&co.dens, &co.vel);
        let (pc, pn, pt) = (power_spectrum(&cub, 128), power_spectrum(&net, 128), power_spectrum(&truth.dens, 128));
        let band = |p: &[f64]| p[nc / 2 + 1..].iter().sum::<f64>();
        let (bc, bn, bt) = (band(&pc) / band(&pt), band(&pn) / band(&pt), band(&pt));
        let (sc_, sn_, st_) = (slope(&pc, nc / 4, 64), slope(&pn, nc / 4, 64), slope(&pt, nc / 4, 64));
        let (ht, hc, hn) = (grad_hist(&truth.dens, 128), grad_hist(&cub, 128), grad_hist(&net, 128));
        let dist = |x: &[f64; 12]| x.iter().zip(&ht).map(|(a, b)| (a - b).abs()).sum::<f64>();
        let (lc, ln) = (l1(&cub, &truth.dens), l1(&net, &truth.dens));
        writeln!(md, "| {name} | {bc:.3} | {bn:.3} | {bt:.2e} | {sc_:.2} | {sn_:.2} | {st_:.2} | {:.3} | {:.3} | {lc:.3e} | {ln:.3e} |", dist(&hc), dist(&hn)).unwrap();
        for (i, v) in [bc, bn, sc_, sn_, st_, dist(&hc), dist(&hn), 1.0].into_iter().enumerate() {
            acc[i] += v;
        }
        cnt += 1;
        // flicker
        let mut ups: Vec<(Vec<f32>, Vec<f32>)> = vec![];
        for (d, v) in &hist {
            ups.push((cubic(d, cd, r, &truth.solid), up(d, v)));
        }
        let (mut fcub, mut fnet, mut fdet) = (0.0, 0.0, 0.0);
        for t in 1..ups.len() {
            fcub += l1(&ups[t].0, &ups[t - 1].0);
            fnet += l1(&ups[t].1, &ups[t - 1].1);
            let dt: Vec<f32> = (0..ups[t].0.len()).map(|i| (ups[t].1[i] - ups[t].0[i]) - (ups[t - 1].1[i] - ups[t - 1].0[i])).collect();
            fdet += dt.iter().map(|v| v.abs() as f64).sum::<f64>() / dt.len() as f64;
        }
        let m = (ups.len() - 1) as f64;
        writeln!(flick, "| {name} | {:.3e} | {:.3e} | {:.3} | {:.3} |", fcub / m, fnet / m, fnet / fcub, fdet / fcub).unwrap();
        fe += fnet / fcub;
        fd += fdet / fcub;
        fcnt += 1;
        // render
        let wd = 2.0f32;
        let tgt = [wd * 0.5, wd * 0.45, wd * 0.5];
        let eye = [tgt[0] + 1.35 * wd * 0.6f32.sin(), tgt[1] + 0.1 * wd, tgt[2] - 1.35 * wd * 0.6f32.cos()];
        let cam = Camera { eye, target: tgt, up: [0.0, 1.0, 0.0], fov_y: 0.65, width: w, height: h };
        let mut scene = Scene::new(cam);
        scene.sun.dir = [0.5, 0.7, -0.4];
        scene.ground = None;
        scene.background = Some([0.04, 0.05, 0.08]);
        let mut sheet = RgbaImage::new(w * 4, h);
        for (i, (field, dm)) in [(&co.dens, nc), (&cub, 128), (&net, 128), (&truth.dens, 128)].into_iter().enumerate() {
            let e: Vec<f32> = field.iter().map(|v| v * 6.0).collect();
            let buf = gpu.storage("ext", (e.len() * 4) as u64);
            gpu.upload(&buf, &e);
            let v = VolumeSource { dims: [dm as u32; 3], origin: [0.0; 3], dx: wd / dm as f32, extinction: Some(&buf), colour: VolumeColour::Uniform([0.92; 3]), extinction_scale: 1.0 };
            let hdr = rend.render(&scene, Some(&v), None, &RenderOptions { samples: 4, ..Default::default() });
            imageops::replace(&mut sheet, &to_image(&hdr, w, h, 1.0), (i as u32 * w) as i64, 0);
        }
        sheet.save(format!("out/nf_upres/eval2_{tag}_{name}.png")).unwrap();
        println!("{name}: band {bc:.3}/{bn:.3} hist {:.3}/{:.3} L1 {lc:.3e}/{ln:.3e} flicker excess {:.3}", dist(&hc), dist(&hn), fnet / fcub);
    }
    let k = cnt as f64;
    writeln!(md, "| **mean** | {:.3} | {:.3} | | {:.2} | {:.2} | {:.2} | {:.3} | {:.3} | | |", acc[0] / k, acc[1] / k, acc[2] / k, acc[3] / k, acc[4] / k, acc[5] / k, acc[6] / k).unwrap();
    writeln!(flick, "| **mean** | | | {:.3} | {:.3} |", fe / fcnt as f64, fd / fcnt as f64).unwrap();
    md += &flick;
    std::fs::write(format!("out/nf_upres/eval2_{tag}.md"), &md).unwrap();
    println!("{}", &md[md.find("## B").unwrap()..]);
}
