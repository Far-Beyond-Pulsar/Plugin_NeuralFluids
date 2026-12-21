//! `eval --weights nf_upres/weights/x.nfw [--tag x] [--data out/upres_data]`: held-out metrics vs baselines.
use nf_upres::data::*;
use nf_upres::metrics::*;
use nf_upres::model::*;
use nf_upres::resample::*;
use std::fmt::Write;

fn arg<T: std::str::FromStr>(name: &str, default: T) -> T {
    let a: Vec<String> = std::env::args().collect();
    a.iter().position(|x| x == name).and_then(|i| a.get(i + 1)).and_then(|s| s.parse().ok()).unwrap_or(default)
}

#[derive(Default, Clone)]
struct Acc {
    e: Errors,
    cons_max: f64,
    cons_tot: f64,
    neg: f64,
    n: usize,
    solid_leak: f64,
    detail: Detail,
    nd: usize,
    spec: Vec<f64>,
    ns: usize,
}

fn add(a: &mut Acc, e: &Errors, cons: (f32, f64), neg: f64, leak: f64) {
    a.e.l1 += e.l1;
    a.e.rmse += e.rmse * e.rmse; // accumulate mse
    a.e.psnr += e.psnr;
    a.e.grad_l1 += e.grad_l1;
    a.e.l1_occ += e.l1_occ;
    a.cons_max = a.cons_max.max(cons.0 as f64);
    a.cons_tot = a.cons_tot.max(cons.1);
    a.neg = a.neg.max(neg);
    a.solid_leak += leak;
    a.n += 1;
}

fn main() {
    let wpath: String = arg("--weights", "nf_upres/weights/r2_h8x2.nfw".to_string());
    let tag: String = arg("--tag", std::path::Path::new(&wpath).file_stem().unwrap().to_string_lossy().to_string());
    let dir: String = arg("--data", "out/upres_data".to_string());
    let model = Model::load(std::path::Path::new(&wpath)).unwrap();
    let r = model.cfg.r;
    let names = ["trilinear (raw)", "cubic (raw)", "trilinear + conserve", "cubic + conserve", "NET (cubic + learned residual + conserve)"];
    let mut acc: Vec<Acc> = vec![Acc::default(); 5];
    let mut fam_l1 = vec![[0.0f64; 2]; 6];
    let mut fam_n = vec![0usize; 6];
    let mut fam_l1_tri = vec![0.0f64; 6];
    let mut nspec = 0;
    let mut fam_mse = vec![[0.0f64; 2]; 6];
    let mut fs_truth = vec![vec![0.0f64; 65]; 6];
    let mut fs_est = vec![vec![vec![0.0f64; 65]; 5]; 6];
    let mut fs_n = vec![0usize; 6];
    let n = 128usize;
    let mut spec_truth = vec![0.0f64; n / 2 + 1];
    let mut spec_est: Vec<Vec<f64>> = vec![vec![0.0; n / 2 + 1]; 5];
    let mut spec_coarse_up = vec![0.0f64; n / 2 + 1];
    let mut detail_acc = Detail::default();
    let mut nd = 0;
    let mut dens_sum = 0.0f64;
    let files: Vec<_> = list_scene_files(std::path::Path::new(&dir));
    for f in files {
        let sc = SceneData::read(&f).unwrap();
        if !is_validation(sc.seed) {
            continue;
        }
        for (fi, fr) in sc.frames.iter().enumerate() {
            let truth = dequant_dens(&fr.dens);
            let vel = dequant_vel(&fr.vel);
            let cv = coarse_view(&truth, &sc.solid, &vel, n, sc.vn, r);
            let cd = cv.cd;
            let tri = upsample(&cv.c, cd, r, Kind::Trilinear);
            let cub = upsample(&cv.c, cd, r, Kind::CatmullRom);
            let mut tri_c = tri.clone();
            shift_to_mean(&mut tri_c, &cv.c, cd, r);
            conserve(&mut tri_c, &cv.c, cd, r, Some(&sc.solid));
            let mut cub_c = cub.clone();
            shift_to_mean(&mut cub_c, &cv.c, cd, r);
            conserve(&mut cub_c, &cv.c, cd, r, Some(&sc.solid));
            let net = model.upscale(&cv.c, cd, &cv.solid, Some(&cv.vel[..]).filter(|_| model.cfg.vel), Some(&sc.solid));
            let est: [&Vec<f32>; 5] = [&tri, &cub, &tri_c, &cub_c, &net];
            for (k, f) in est.iter().enumerate() {
                let e = errors(f, &truth, n);
                let cons = conservation_error(f, &cv.c, cd, r);
                let neg = f.iter().fold(0.0f32, |a, &b| a.min(b)).abs() as f64;
                let leak = f.iter().zip(&sc.solid).filter(|(_, &s)| s != 0).map(|(v, _)| v.abs() as f64).sum::<f64>() / (sc.solid.iter().filter(|&&s| s != 0).count().max(1) as f64);
                add(&mut acc[k], &e, cons, neg, leak);
            }
            let fam = sc.family as usize;
            fam_l1[fam][0] += errors(&cub_c, &truth, n).l1;
            fam_l1[fam][1] += errors(&net, &truth, n).l1;
            fam_l1_tri[fam] += errors(&tri_c, &truth, n).l1;
            fam_n[fam] += 1;
            fam_mse[fam][0] += errors(&cub_c, &truth, n).rmse.powi(2);
            fam_mse[fam][1] += errors(&net, &truth, n).rmse.powi(2);
            // detail agreement vs the shifted cubic baseline (before clamping, the quantity the net adds to)
            let base = baseline_shifted(&cv.c, cd, r, Kind::CatmullRom);
            let d = detail(&net, &truth, &base);
            detail_acc.corr += d.corr;
            detail_acc.energy_ratio += d.energy_ratio;
            detail_acc.resid_ratio += d.resid_ratio;
            nd += 1;
            dens_sum += truth.iter().map(|&v| v as f64).sum::<f64>() / truth.len() as f64;
            if fi % 3 == 0 {
                let st = power_spectrum(&truth, n);
                for k in 0..st.len() {
                    spec_truth[k] += st[k];
                }
                for (j, f) in est.iter().enumerate() {
                    let s = power_spectrum(f, n);
                    for k in 0..s.len() {
                        spec_est[j][k] += s[k];
                    }
                }
                let _ = &mut spec_coarse_up;
                nspec += 1;
                fs_n[fam] += 1;
                for k in 0..st.len() { fs_truth[fam][k] += st[k]; }
                for (j, f) in est.iter().enumerate() {
                    let s = power_spectrum(f, n);
                    for k in 0..s.len() { fs_est[fam][j][k] += s[k]; }
                }
            }
        }
        println!("{} done", f.display());
    }
    let mut md = String::new();
    let nfr = acc[0].n as f64;
    writeln!(md, "### {tag}: r={r}, {} held-out frames ({} scenes), fine grid {n}^3, mean density {:.4}\n", acc[0].n, 15, dens_sum / nd as f64).unwrap();
    writeln!(md, "| method | L1 | RMSE | PSNR dB | grad L1 | L1 on smoke voxels | max coarse-mean error | total-mass error (worst frame) | min value | density inside solids (mean) |").unwrap();
    writeln!(md, "|---|---|---|---|---|---|---|---|---|---|").unwrap();
    for (k, a) in acc.iter().enumerate() {
        writeln!(
            md,
            "| {} | {:.3e} | {:.3e} | {:.2} | {:.3e} | {:.3e} | {:.2e} | {:.2e} | -{:.2e} | {:.2e} |",
            names[k],
            a.e.l1 / nfr,
            (a.e.rmse / nfr).sqrt(),
            a.e.psnr / nfr,
            a.e.grad_l1 / nfr,
            a.e.l1_occ / nfr,
            a.cons_max,
            a.cons_tot,
            a.neg,
            a.solid_leak / nfr
        )
        .unwrap();
    }
    writeln!(md, "\nNET vs cubic + conserve: L1 {:+.1} %, RMSE {:+.1} %, grad L1 {:+.1} %.\n", 100.0 * (acc[4].e.l1 / acc[3].e.l1 - 1.0), 100.0 * ((acc[4].e.rmse / acc[3].e.rmse).sqrt() - 1.0), 100.0 * (acc[4].e.grad_l1 / acc[3].e.grad_l1 - 1.0)).unwrap();
    writeln!(md, "Per family L1 (mean over held-out frames): trilinear+conserve / cubic+conserve / NET\n").unwrap();
    writeln!(md, "| family | frames | trilinear+c | cubic+c | NET | NET vs cubic+c |\n|---|---|---|---|---|---|").unwrap();
    for f in 0..6 {
        if fam_n[f] > 0 {
            let k = fam_n[f] as f64;
            writeln!(md, "| {} | {} | {:.3e} | {:.3e} | {:.3e} | {:+.1} % |", FAMILIES[f], fam_n[f], fam_l1_tri[f] / k, fam_l1[f][0] / k, fam_l1[f][1] / k, 100.0 * (fam_l1[f][1] / fam_l1[f][0] - 1.0)).unwrap();
        }
    }
    {
        let (mut a, mut b, mut c, mut d, mut k) = (0.0, 0.0, 0.0, 0.0, 0.0);
        for f in 0..6 { if f != 3 { a += fam_l1[f][0]; b += fam_l1[f][1]; c += fam_mse[f][0]; d += fam_mse[f][1]; k += fam_n[f] as f64; } }
        writeln!(md, "\nExcluding wind_pillars (frame-weighted over the other families): cubic+conserve L1 {:.3e}, NET L1 {:.3e} ({:+.1} %); RMSE {:.3e} vs {:.3e} ({:+.1} %).\n", a / k, b / k, 100.0 * (b / a - 1.0), (c / k).sqrt(), (d / k).sqrt(), 100.0 * ((d / c).sqrt() - 1.0)).unwrap();
    }
    let nd = nd as f64;
    writeln!(md, "\nDetail agreement (NET minus shifted-cubic baseline vs truth minus baseline): cosine {:.3}, energy ratio {:.3}, residual ratio {:.3} (residual < 1 means the added detail reduces the error on average; > 1 means it adds error)\n", detail_acc.corr / nd, detail_acc.energy_ratio / nd, detail_acc.resid_ratio / nd).unwrap();
    // spectrum
    let bands: Vec<(usize, usize)> = if r == 2 { vec![(1, 8), (9, 16), (17, 32), (33, 64)] } else { vec![(1, 4), (5, 8), (9, 16), (17, 32), (33, 64)] };
    writeln!(md, "Power spectrum ratio E(method)/E(truth) of the fine density, summed per band of |k| (fine-grid wavenumber; the coarse grid's Nyquist is k = {}); {} frames\n", 64 / r, nspec).unwrap();
    write!(md, "| method |").unwrap();
    for b in &bands {
        write!(md, " k {}-{} |", b.0, b.1).unwrap();
    }
    writeln!(md, "\n|---|{}", "---|".repeat(bands.len())).unwrap();
    for (j, nm) in names.iter().enumerate() {
        write!(md, "| {nm} |").unwrap();
        for b in &bands {
            let e: f64 = (b.0..=b.1).map(|k| spec_est[j][k]).sum();
            let t: f64 = (b.0..=b.1).map(|k| spec_truth[k]).sum();
            write!(md, " {:.3} |", e / t).unwrap();
        }
        writeln!(md).unwrap();
    }
    writeln!(md, "\nPer family spectrum ratio E(method)/E(truth) per band (cubic+conserve | NET):\n").unwrap();
    write!(md, "| family |").unwrap();
    for b in &bands { write!(md, " k {}-{} |", b.0, b.1).unwrap(); }
    writeln!(md, "\n|---|{}", "---|".repeat(bands.len())).unwrap();
    for f in 0..6 {
        if fs_n[f] == 0 { continue; }
        write!(md, "| {} |", FAMILIES[f]).unwrap();
        for b in &bands {
            let t: f64 = (b.0..=b.1).map(|k| fs_truth[f][k]).sum();
            let c: f64 = (b.0..=b.1).map(|k| fs_est[f][3][k]).sum();
            let e: f64 = (b.0..=b.1).map(|k| fs_est[f][4][k]).sum();
            write!(md, " {:.2} / {:.2} |", c / t, e / t).unwrap();
        }
        writeln!(md).unwrap();
    }
    println!("{md}");
    std::fs::create_dir_all("out/nf_upres").unwrap();
    std::fs::write(format!("out/nf_upres/eval_{tag}.md"), &md).unwrap();
    let mut csv = String::from("k,truth,trilinear,cubic,trilinear_c,cubic_c,net\n");
    for k in 1..=n / 2 {
        writeln!(csv, "{k},{:.4e},{:.4e},{:.4e},{:.4e},{:.4e},{:.4e}", spec_truth[k] / nspec as f64, spec_est[0][k] / nspec as f64, spec_est[1][k] / nspec as f64, spec_est[2][k] / nspec as f64, spec_est[3][k] / nspec as f64, spec_est[4][k] / nspec as f64).unwrap();
    }
    std::fs::write(format!("out/nf_upres/spectrum_{tag}.csv"), csv).unwrap();
}
