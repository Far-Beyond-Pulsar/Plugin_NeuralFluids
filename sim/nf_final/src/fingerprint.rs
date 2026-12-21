//! (13) State fingerprints for A/B checks of two builds: `nf_final fingerprint` runs a fixed set of deterministic cases
//! (every projection path the solver has, the culled / f16 advection variants, a closed singular box, the liquid) and
//! writes their final state to `out/bench_final/fp/<NF_FP_TAG>/<case>.bin`; `nf_final fpcmp <tagA> <tagB>` compares two
//! such runs field by field (max absolute difference relative to the field's max magnitude).
use crate::*;
use nf_liquid::{LiquidConfig, LiquidQuality, LiquidSystem};
use nf_solver::*;
use std::sync::Arc;

fn dir(tag: &str) -> std::path::PathBuf {
    let d = out_dir().join("fp").join(tag);
    std::fs::create_dir_all(&d).unwrap();
    d
}

/// (name, fields) of every case.
type Case = (String, Vec<(&'static str, Vec<f32>)>);

fn gas(gpu: &Arc<Gpu>, name: &str, mut s: FluidSystem, steps: u32) -> Case {
    s.cfg.substeps = Some(1);
    for _ in 0..steps {
        s.step(0.02);
    }
    let [u, v, w] = s.read_velocity();
    let c: Vec<f32> = s.read_species().into_iter().flatten().collect();
    let q: Vec<f32> = gpu.read(&s.g.q, s.n_cells());
    (name.to_string(), vec![("u", u), ("v", v), ("w", w), ("species", c), ("q", q)])
}

fn cases(gpu: &Arc<Gpu>) -> Vec<Case> {
    let mut out = vec![];
    for n in [64u32, 128] {
        out.push(gas(gpu, &format!("plume{n}_faithful"), scenes::smoke_plume(gpu, [n; 3]), if n == 64 { 40 } else { 20 }));
    }
    let odd = [48u32, 80, 40];
    for level in [QualityLevel::Fastest, QualityLevel::Max] {
        let mut s = scenes::smoke_plume(gpu, odd);
        let p = FluidPreset::of(level);
        s.set_projection(p.projection);
        s.set_quality(p.quality);
        out.push(gas(gpu, &format!("plume_odd_{}", level.name()), s, 30));
    }
    {
        let mut s = scenes::smoke_plume(gpu, odd);
        let mut q = QualitySettings::default();
        q.projection.early_out = Some(1e-3);
        q.projection.cycle = CycleKind::W { levels: 2 };
        s.set_projection(ProjectionKind::Multigrid { vcycles: 4, pre: 2, post: 2 });
        s.set_quality(q);
        out.push(gas(gpu, "plume_odd_gated_w2", s, 30));
    }
    {
        let mut s = scenes::smoke_plume(gpu, odd);
        let mut q = QualitySettings::default();
        q.projection.half_res = Some(HalfRes { vcycles: 2, post: 1 });
        s.set_quality(q);
        out.push(gas(gpu, "plume_odd_half_res", s, 30));
    }
    for (name, kind) in [("rt_exact", ProjectionKind::Exact), ("rt_rbgs", ProjectionKind::Rbgs { iters: 10 }), ("rt_jacobi", ProjectionKind::Jacobi { iters: 9 }), ("rt_mg_v11", ProjectionKind::Multigrid { vcycles: 3, pre: 1, post: 1 })] {
        let mut s = scenes::rayleigh_taylor(gpu, [32, 64, 32]);
        s.set_projection(kind);
        out.push(gas(gpu, name, s, 20));
    }
    {
        let mut s = scenes::vortex_ring(gpu, [48, 48, 48]);
        s.cfg.viscosity_iters = 4;
        out.push(gas(gpu, "ring_bfecc", {
            s.cfg.velocity_scheme = AdvectionScheme::MacCormack;
            s.cfg.species_scheme = AdvectionScheme::Bfecc;
            s
        }, 20));
    }
    for n in [48u32, 64] {
        let dims = [n, n, n];
        let c = LiquidConfig::new(dims, 1.0 / n as f32).with_quality(LiquidQuality::Faithful);
        let mut s = LiquidSystem::new(gpu, c);
        let d = s.cfg.domain();
        s.seed_box([0.0; 3], [d[0] * 0.45, d[1] * 0.6, d[2]], 0, [0.0; 3]);
        for _ in 0..30 {
            s.step(1.0 / 60.0);
        }
        let p: Vec<f32> = s.read_particles().into_iter().flatten().collect();
        let v: Vec<f32> = s.read_velocities().into_iter().flatten().collect();
        let fc = s.g.face_counts();
        let u: Vec<f32> = gpu.read(&s.g.u, fc[0]);
        let q: Vec<f32> = gpu.read(&s.g.q, s.g.n_cells());
        out.push((format!("dam{n}"), vec![("pos", p), ("vel", v), ("u", u), ("q", q)]));
    }
    out
}

pub fn run(gpu: &Arc<Gpu>) {
    let tag = std::env::var("NF_FP_TAG").unwrap_or_else(|_| "current".to_string());
    let d = dir(&tag);
    for (name, fields) in cases(gpu) {
        let mut bytes = vec![];
        for (fname, v) in &fields {
            bytes.extend_from_slice(&(fname.len() as u32).to_le_bytes());
            bytes.extend_from_slice(fname.as_bytes());
            bytes.extend_from_slice(&(v.len() as u32).to_le_bytes());
            bytes.extend_from_slice(bytemuck::cast_slice(v));
        }
        std::fs::write(d.join(format!("{name}.bin")), bytes).unwrap();
        eprintln!("{name}: {} fields", fields.len());
    }
}

fn load(p: &std::path::Path) -> Vec<(String, Vec<f32>)> {
    let b = std::fs::read(p).unwrap();
    let mut i = 0;
    let mut out = vec![];
    let rd = |i: &mut usize| {
        let v = u32::from_le_bytes(b[*i..*i + 4].try_into().unwrap()) as usize;
        *i += 4;
        v
    };
    while i < b.len() {
        let l = rd(&mut i);
        let name = String::from_utf8(b[i..i + l].to_vec()).unwrap();
        i += l;
        let n = rd(&mut i);
        let v: Vec<f32> = bytemuck::pod_collect_to_vec(&b[i..i + 4 * n]);
        i += 4 * n;
        out.push((name, v));
    }
    out
}

/// Compare two fingerprint runs; prints one line per case and field.
pub fn compare(a: &str, b: &str) {
    let (da, db) = (dir(a), dir(b));
    let mut names: Vec<_> = std::fs::read_dir(&da).unwrap().filter_map(|e| e.ok()).map(|e| e.file_name()).collect();
    names.sort();
    for n in names {
        let (fa, fb) = (load(&da.join(&n)), load(&db.join(&n)));
        let mut line = format!("{:24}", n.to_string_lossy().trim_end_matches(".bin"));
        for ((name, x), (_, y)) in fa.iter().zip(fb.iter()) {
            let scale = x.iter().fold(0f32, |m, v| m.max(v.abs())).max(1e-30);
            let mut diff = 0f32;
            let mut ndiff = 0usize;
            for (p, q) in x.iter().zip(y.iter()) {
                if p.to_bits() != q.to_bits() {
                    ndiff += 1;
                    diff = diff.max((p - q).abs());
                }
            }
            if x.len() != y.len() {
                line += &format!(" {name}: LENGTH {} vs {}", x.len(), y.len());
            } else if ndiff == 0 {
                line += &format!(" {name}: identical");
            } else {
                line += &format!(" {name}: {ndiff} differ, max {:.2e} rel", diff / scale);
            }
        }
        println!("{line}");
    }
}
