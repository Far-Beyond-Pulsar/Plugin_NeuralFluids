//! GPU network vs the CPU `Net::forward` reference (parity), on synthetic cases, solver dumps and padded sizes,
//! and the `Projection::Neural` wiring. Run: `cargo test -p nf_solver --release --test neural -- --nocapture`.

#![expect(clippy::disallowed_methods)]

mod common;
use common::*;
use nf_neural::case::{Case, FLUID, SOLID};
use nf_neural::dataset::{generate, GenConfig};
use nf_neural::net::{self, Net, NetConfig};
use nf_solver::neural::*;
use nf_solver::*;
use std::sync::Arc;

fn load_case(gpu: &Arc<nf_core::Gpu>, c: &Case) -> MacBuffers {
    let d = c.dims.map(|x| x as u32);
    let mut g = MacBuffers::new(gpu, d);
    g.singular = false;
    gpu.upload(&g.label, &c.label);
    gpu.upload(&g.bx, &c.bx);
    gpu.upload(&g.by, &c.by);
    gpu.upload(&g.bz, &c.bz);
    gpu.upload(&g.d, &c.d);
    let qp: Vec<f32> = c
        .q_prev
        .iter()
        .zip(&c.label)
        .map(|(&q, &l)| if l == FLUID { q } else { 0.0 })
        .collect();
    gpu.upload(&g.q, &qp);
    g
}

/// CPU reference in physical units: `forward(features(normalize(c))) * mask * sd / bmax`.
fn cpu_ref(net: &Net, c: &Case) -> Vec<f32> {
    let (cn, norm) = net::normalize(c);
    let f = net::features(&cn, 10);
    let q = net.forward(&f, &net::fluid_mask(&cn), cn.dims);
    q.iter().map(|v| v * norm.q_scale()).collect()
}

fn run_gpu(gpu: &Arc<nf_core::Gpu>, net: &Net, g: &MacBuffers) -> Vec<f32> {
    let mut p = GpuNet::new(gpu, net, g.dims).expect("supported net");
    let mut enc = gpu.device.create_command_encoder(&Default::default());
    use nf_solver::NeuralPass;
    p.encode(&mut enc, g);
    gpu.queue.submit([enc.finish()]);
    gpu.read(&g.q, g.n_cells())
}

fn rel_diff(a: &[f32], b: &[f32]) -> f64 {
    let m = b.iter().fold(0.0f32, |x, &v| x.max(v.abs())).max(1e-12) as f64;
    a.iter()
        .zip(b)
        .fold(0.0f64, |x, (&p, &q)| x.max((p - q).abs() as f64))
        / m
}

/// A net with every weight and bias non-trivial (the shipped nets have a zero-initialised last layer only at start).
fn random_net(cfg: NetConfig, seed: u64) -> Net {
    let mut n = Net::new(cfg, seed);
    let mut rng = nf_neural::rng::Rng::new(seed ^ 77);
    let last = n.layers.len() - 1;
    for (i, l) in n.layers.clone().iter().enumerate() {
        let s = if i == last { 0.3 } else { 0.0 };
        for w in &mut n.theta[l.w_off..l.b_off] {
            if i == last {
                *w = rng.normal() * s;
            }
        }
        for b in &mut n.theta[l.b_off..l.b_off + l.cout] {
            *b = rng.normal() * 0.2;
        }
    }
    n
}

#[test]
fn parity_random_weights_synthetic_cases() {
    let Some(gpu) = gpu() else { return };
    let net = random_net(NetConfig::default_cfg(), 3);
    let mut worst = 0.0f64;
    for (seed, dims) in [
        (1u64, [32, 32, 32]),
        (2, [16, 24, 8]),
        (3, [40, 16, 24]),
        (4, [32, 32, 32]),
    ] {
        let c = generate(
            seed,
            &GenConfig {
                solve: false,
                ..GenConfig::train(dims)
            },
        )
        .case;
        let g = load_case(&gpu, &c);
        let (gq, cq) = (run_gpu(&gpu, &net, &g), cpu_ref(&net, &c));
        let r = rel_diff(&gq, &cq);
        eprintln!(
            "random weights, seed {seed} {dims:?}: max|gpu-cpu|/max|cpu| = {r:.2e} (max|q| {:.3e})",
            cq.iter().fold(0.0f32, |a, &b| a.max(b.abs()))
        );
        worst = worst.max(r);
        assert!(r < 1e-4, "parity {r}");
    }
    eprintln!("worst {worst:.2e}");
}

#[test]
fn parity_trained_weights_synthetic_and_dumped() {
    let Some(gpu) = gpu() else { return };
    let dumps = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../out/dumps");
    for (name, bytes, m) in [
        ("budget", EMBEDDED_BUDGET, 8usize),
        ("large", EMBEDDED_LARGE, 16),
    ] {
        let net = Net::from_bytes(bytes).unwrap();
        let mut cases: Vec<(String, Case)> = vec![];
        for seed in 10..13u64 {
            cases.push((
                format!("synthetic {seed}"),
                generate(
                    seed,
                    &GenConfig {
                        solve: false,
                        ..GenConfig::train([32, 32, 32])
                    },
                )
                .case,
            ));
        }
        let mut files: Vec<_> = std::fs::read_dir(&dumps)
            .map(|d| {
                d.flatten()
                    .map(|e| e.path())
                    .filter(|p| p.extension().is_some_and(|e| e == "nfpc"))
                    .collect()
            })
            .unwrap_or_default();
        files.sort();
        let pick: Vec<_> = (0..files.len())
            .step_by((files.len() / 8).max(1))
            .map(|i| files[i].clone())
            .collect();
        for f in pick {
            let c = nf_solver::casedump::read_case_file(&f).unwrap();
            if c.dims.iter().all(|d| d % m == 0) {
                cases.push((f.file_name().unwrap().to_string_lossy().into_owned(), c));
            }
        }
        let mut worst = 0.0f64;
        for (label, c) in &cases {
            let g = load_case(&gpu, c);
            let maxd = (0..c.n())
                .filter(|&i| c.label[i] == FLUID)
                .fold(0.0f32, |a, i| a.max(c.d[i].abs()));
            if maxd == 0.0 {
                // D = 0: the pass returns exactly q = 0 (the CPU reference would return the bias-driven constant field)
                let q = run_gpu(&gpu, &net, &g);
                assert!(
                    q.iter().all(|&v| v == 0.0),
                    "{label}: q must be 0 for D = 0"
                );
                eprintln!("{name} net, {label}: D = 0 -> q = 0 exactly");
                continue;
            }
            let r = rel_diff(&run_gpu(&gpu, &net, &g), &cpu_ref(&net, c));
            worst = worst.max(r);
            eprintln!("{name} net, {label} {:?}: rel max diff {r:.2e}", c.dims);
            assert!(r < 1e-4, "{name} {label}: {r}");
        }
        eprintln!("{name}: {} cases, worst {worst:.2e}", cases.len());
    }
}

/// Pad a case to `pd` with SOLID cells (zero features), the CPU equivalent of the GPU's padding.
fn pad_case(c: &Case, pd: [usize; 3]) -> Case {
    let mut o = Case::empty(pd);
    o.label.fill(SOLID);
    let [nx, ny, nz] = c.dims;
    for z in 0..nz {
        for y in 0..ny {
            for x in 0..nx {
                let (i, j) = (c.ci(x, y, z), o.ci(x, y, z));
                o.label[j] = c.label[i];
                o.d[j] = c.d[i];
                o.q_prev[j] = c.q_prev[i];
            }
        }
    }
    for z in 0..nz {
        for y in 0..ny {
            for x in 0..=nx {
                o.bx[x + (pd[0] + 1) * (y + pd[1] * z)] = c.bx[x + (nx + 1) * (y + ny * z)];
            }
        }
    }
    for z in 0..nz {
        for y in 0..=ny {
            for x in 0..nx {
                o.by[x + pd[0] * (y + (pd[1] + 1) * z)] = c.by[x + nx * (y + (ny + 1) * z)];
            }
        }
    }
    for z in 0..=nz {
        for y in 0..ny {
            for x in 0..nx {
                o.bz[x + pd[0] * (y + pd[1] * z)] = c.bz[x + nx * (y + ny * z)];
            }
        }
    }
    o
}

#[test]
fn parity_padded_dims() {
    let Some(gpu) = gpu() else { return };
    let net = random_net(NetConfig::default_cfg(), 9);
    let dims = [20usize, 12, 27];
    let c = generate(
        5,
        &GenConfig {
            solve: false,
            ..GenConfig::train(dims)
        },
    )
    .case;
    let pd = dims.map(|d| d.div_ceil(8) * 8);
    let cp = pad_case(&c, pd);
    let g = load_case(&gpu, &c);
    let p = GpuNet::new(&gpu, &net, g.dims).unwrap();
    assert_eq!(p.padded_dims(), pd.map(|d| d as u32));
    let gq = run_gpu(&gpu, &net, &g);
    let cq_pad = cpu_ref(&net, &cp);
    let mut cq = vec![0.0f32; c.n()];
    for z in 0..dims[2] {
        for y in 0..dims[1] {
            for x in 0..dims[0] {
                cq[c.ci(x, y, z)] = cq_pad[cp.ci(x, y, z)];
            }
        }
    }
    let r = rel_diff(&gq, &cq);
    eprintln!("padded {dims:?} -> {pd:?}: rel max diff {r:.2e}");
    assert!(r < 1e-4, "{r}");
}

#[test]
fn neural_projection_runs_and_reduces_residual() {
    let Some(gpu) = gpu() else { return };
    let dims = [32u32, 32, 32];
    let g = make_case(
        &gpu,
        dims,
        |_, y, _| if y < 16 { 1.0 } else { 1.0 / 20.0 },
        [false, false, false, true, false, false],
        1.0,
        4,
    );
    let mut proj = Projection::new(&gpu, dims, ProjectionKind::Neural { polish_sweeps: 2 });
    // without a network: the documented error
    let mut enc = gpu.device.create_command_encoder(&Default::default());
    assert!(matches!(
        proj.encode(&mut enc, &g),
        Err(ProjectionError::NeuralUnavailable)
    ));
    drop(enc);
    proj.install_embedded_neural();
    let mut enc = gpu.device.create_command_encoder(&Default::default());
    proj.encode(&mut enc, &g).unwrap();
    gpu.queue.submit([enc.finish()]);
    let st = proj.residual(&g);
    let rel = st.l2_residual / st.l2_d;
    eprintln!(
        "neural + 2 RBGS on a 1:20 layered case: |Aq-D|/|D| = {rel:.3}, div after / max|D| = {:.3}",
        st.max_div_after / st.max_d
    );
    assert!(rel < 0.8 && rel.is_finite());
}
