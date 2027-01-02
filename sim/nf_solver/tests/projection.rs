#![expect(clippy::disallowed_methods)]

mod common;
use common::*;
use nf_solver::kernels::Pipes;
use nf_solver::*;

fn blobby(x: usize, y: usize, z: usize) -> f32 {
    let (fx, fy, fz) = (x as f32 - 16.0, y as f32 - 14.0, z as f32 - 16.0);
    if (fx * fx + fy * fy + fz * fz).sqrt() < 5.0 {
        return 0.0;
    } // solid ball
    if (x + 2 * y) % 11 < 3 && z > 20 {
        50.0
    } else if y < 8 {
        20.0
    } else {
        1.0
    }
}

#[test]
fn kinds_reduce_divergence() {
    let Some(gpu) = gpu() else { return };
    // 32^3, density 1:100 layers plus a solid ball, top side open (non-singular)
    for (name, open) in [
        ("open top", [false, false, false, true, false, false]),
        ("closed", [false; 6]),
    ] {
        let mut rows = vec![];
        for (kind, tol) in [
            (ProjectionKind::Exact, 2e-4f32),
            (
                ProjectionKind::Multigrid {
                    vcycles: 4,
                    pre: 2,
                    post: 2,
                },
                5e-2,
            ),
            (ProjectionKind::Rbgs { iters: 200 }, 1e-2),
            (ProjectionKind::Jacobi { iters: 200 }, 5e-2),
        ] {
            let g = make_case(&gpu, [32, 32, 32], blobby, open, 2.0, 7);
            let st = project(&gpu, &g, kind);
            let rel = st.max_div_after / st.max_d;
            println!("{name:9} {kind:?}: max|D| {:.3e}  max|div after| {:.3e}  ratio {:.3e}  (tol {tol})", st.max_d, st.max_div_after, rel);
            assert!(rel < tol, "{name} {kind:?}: ratio {rel} >= {tol}");
            rows.push(rel);
        }
    }
}

#[test]
fn exact_matches_residual() {
    let Some(gpu) = gpu() else { return };
    for dims in [[32u32, 32, 32], [48, 24, 40], [64, 64, 64]] {
        for open in [[false; 6], [false, false, false, true, false, false]] {
            let g = make_case(
                &gpu,
                dims,
                |_, y, _| if y < dims[1] as usize / 3 { 30.0 } else { 1.0 },
                open,
                1.0,
                3,
            );
            let mut p =
                Projection::with_pipes(&gpu, &pipes().unwrap(), dims, ProjectionKind::Exact);
            let mut enc = gpu.device.create_command_encoder(&Default::default());
            p.encode_divergence(&mut enc, &g);
            gpu.queue.submit([enc.finish()]);
            let mut enc = gpu.device.create_command_encoder(&Default::default());
            p.encode_solve(&mut enc, &g);
            gpu.queue.submit([enc.finish()]);
            let st = p.residual(&g);
            let rel = st.max_residual / st.max_d;
            println!(
                "{dims:?} open={} exact: max|Aq-D|/max|D| = {rel:.3e}, L2 {:.3e}",
                open[3],
                st.l2_residual / st.l2_d
            );
            assert!(rel < 1e-5, "{rel}");
        }
    }
}

fn mg_factor(
    gpu: &std::sync::Arc<nf_core::Gpu>,
    rho: impl Fn(usize, usize, usize) -> f32 + Copy,
    open: [bool; 6],
    dims: [u32; 3],
) -> (Vec<f64>, f64) {
    let g = make_case(gpu, dims, rho, open, 1.0, 11);
    let pipes = pipes().unwrap();
    let mut p = Projection::with_pipes(gpu, &pipes, dims, ProjectionKind::Exact);
    p.coarse_damp = 1.0; // the plain V-cycle is what the factor is quoted for
    let mut enc = gpu.device.create_command_encoder(&Default::default());
    p.encode_divergence(&mut enc, &g);
    gpu.queue.submit([enc.finish()]);
    let n = g.n_cells();
    let st0 = p.residual(&g);
    let mut norms = vec![st0.l2_d];
    for k in 1..=7u32 {
        gpu.upload(&g.q, &vec![0.0f32; n]);
        p.set_kind(ProjectionKind::Multigrid {
            vcycles: k,
            pre: 2,
            post: 2,
        });
        let mut enc = gpu.device.create_command_encoder(&Default::default());
        p.encode_solve(&mut enc, &g);
        gpu.queue.submit([enc.finish()]);
        norms.push(p.residual(&g).l2_residual);
    }
    // asymptotic factor: geometric mean over cycles 1..m, stopping before the f32 floor (residual > 1e-5 |D|)
    let m = (1..norms.len())
        .take_while(|&k| norms[k] > 1e-5 * norms[0])
        .last()
        .unwrap();
    let f = (norms[m] / norms[1]).powf(1.0 / (m - 1) as f64);
    (norms, f)
}

#[test]
fn multigrid_convergence_factor() {
    let Some(gpu) = gpu() else { return };
    let open = [false, false, false, true, false, false];
    let (n1, f1) = mg_factor(&gpu, |_, _, _| 1.0, open, [64, 64, 64]);
    println!(
        "constant coefficient 64^3, open top: residual L2 per V(2,2): {:?}\n  factor = {f1:.3}",
        n1
    );
    let (n2, f2) = mg_factor(
        &gpu,
        |_, y, _| if y < 20 { 100.0 } else { 1.0 },
        open,
        [64, 64, 64],
    );
    println!(
        "1:100 layered 64^3 (interface at y=20), open top: {:?}\n  factor = {f2:.3}",
        n2
    );
    let (n3, f3) = mg_factor(
        &gpu,
        |x, y, z| {
            if ((x / 8) + (y / 8) + (z / 8)) % 2 == 0 {
                100.0
            } else {
                1.0
            }
        },
        open,
        [64, 64, 64],
    );
    println!(
        "1:100 checkerboard of 8-cell blocks 64^3: {:?}\n  factor = {f3:.3}",
        n3
    );
    let (_, f4) = mg_factor(&gpu, |_, _, _| 1.0, [false; 6], [64, 64, 64]);
    println!("constant coefficient, closed (singular) 64^3: factor = {f4:.3}");
    assert!(f1 < 0.3, "constant coefficient factor {f1}");
    assert!(f2 < 0.5, "1:100 layered factor {f2}");
}

#[test]
fn rbgs_beats_jacobi_per_sweep() {
    let Some(gpu) = gpu() else { return };
    let dims = [32u32, 32, 32];
    let mut res = vec![];
    for kind in [
        ProjectionKind::Jacobi { iters: 40 },
        ProjectionKind::Rbgs { iters: 40 },
    ] {
        let g = make_case(
            &gpu,
            dims,
            |_, y, _| if y < 10 { 10.0 } else { 1.0 },
            [false, false, false, true, false, false],
            1.0,
            5,
        );
        let mut p = Projection::with_pipes(&gpu, &pipes().unwrap(), dims, kind);
        let mut enc = gpu.device.create_command_encoder(&Default::default());
        p.encode_divergence(&mut enc, &g);
        gpu.queue.submit([enc.finish()]);
        let mut enc = gpu.device.create_command_encoder(&Default::default());
        p.encode_solve(&mut enc, &g);
        gpu.queue.submit([enc.finish()]);
        let s = p.residual(&g);
        println!(
            "{kind:?}: residual L2 / |D| = {:.4e}",
            s.l2_residual / s.l2_d
        );
        res.push(s.l2_residual / s.l2_d);
    }
    assert!(
        res[1] < res[0],
        "RBGS {} not better than Jacobi {}",
        res[1],
        res[0]
    );
    assert!(res[1] < 0.7 * res[0], "expected a clear margin");
}

#[test]
fn neural_kind_is_unimplemented_error() {
    let Some(gpu) = gpu() else { return };
    let g = make_case(&gpu, [16, 16, 16], |_, _, _| 1.0, [false; 6], 1.0, 1);
    let mut p = Projection::with_pipes(
        &gpu,
        &pipes().unwrap(),
        [16, 16, 16],
        ProjectionKind::Neural { polish_sweeps: 2 },
    );
    let mut enc = gpu.device.create_command_encoder(&Default::default());
    assert_eq!(
        p.encode(&mut enc, &g),
        Err(ProjectionError::NeuralUnavailable)
    );
}

#[test]
fn neural_hook_runs_before_polish() {
    // a stand-in network pass that writes the exact solution of a trivial case: the slot is wired in order
    let Some(gpu) = gpu() else { return };
    struct Zero(
        std::sync::Arc<nf_core::Gpu>,
        std::sync::Arc<std::sync::atomic::AtomicU32>,
    );
    impl NeuralPass for Zero {
        fn encode(&mut self, _enc: &mut wgpu::CommandEncoder, g: &MacBuffers) {
            self.0.upload(&g.q, &vec![0.0f32; g.n_cells()]);
            self.1.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        }
    }
    let g = make_case(
        &gpu,
        [16, 16, 16],
        |_, _, _| 1.0,
        [false, false, false, true, false, false],
        1.0,
        1,
    );
    let cnt = std::sync::Arc::new(std::sync::atomic::AtomicU32::new(0));
    let mut p = Projection::with_pipes(
        &gpu,
        &pipes().unwrap(),
        [16, 16, 16],
        ProjectionKind::Neural { polish_sweeps: 60 },
    );
    p.set_neural_pass(Some(Box::new(Zero(gpu.clone(), cnt.clone()))));
    let mut enc = gpu.device.create_command_encoder(&Default::default());
    p.encode(&mut enc, &g).unwrap();
    gpu.queue.submit([enc.finish()]);
    assert_eq!(cnt.load(std::sync::atomic::Ordering::SeqCst), 1);
    let st = p.residual(&g);
    println!(
        "neural stub + 60 polish sweeps: div ratio {:.3e}",
        st.max_div_after / st.max_d
    );
    assert!(st.max_div_after / st.max_d < 0.2);
}

#[test]
fn dump_case_roundtrip() {
    let Some(gpu) = gpu() else { return };
    let dims = [16u32, 8, 8];
    let g = make_case(
        &gpu,
        dims,
        |x, _, _| if x == 3 { 0.0 } else { 2.0 },
        [false; 6],
        1.0,
        9,
    );
    let mut p = Projection::with_pipes(&gpu, &pipes().unwrap(), dims, ProjectionKind::Exact);
    let mut enc = gpu.device.create_command_encoder(&Default::default());
    p.encode_divergence(&mut enc, &g);
    gpu.queue.submit([enc.finish()]);
    let path = std::env::temp_dir().join("nf_case_test.nfpc");
    dump_case(&gpu, &g, &path, None, None).unwrap();
    let b = std::fs::read(&path).unwrap();
    assert_eq!(&b[0..4], b"NFPC");
    let n = 16 * 8 * 8usize;
    let fc = face_counts(dims);
    assert_eq!(b.len(), 20 + 4 * (n + fc[0] + fc[1] + fc[2] + 3 * n));
    let _ = Pipes::new;
}

#[test]
fn multigrid_warm_start_robust_in_plume_scene() {
    // a warm-started single V(2,2) per step in the plume scene (sphere obstacle, open sides, emitter) must
    // keep the worst-cell divergence a small fraction of max|D|; the undamped cycle over-corrects (printed)
    let Some(gpu) = gpu() else { return };
    let mut res = vec![];
    for damp in [1.0f32, 0.9] {
        let mut s = scenes::smoke_plume(&gpu, [64, 64, 64]);
        s.cfg.substeps = Some(1);
        s.set_projection(ProjectionKind::Multigrid {
            vcycles: 1,
            pre: 2,
            post: 2,
        });
        s.proj.coarse_damp = damp;
        let mut worst = 0.0f32;
        for k in 0..40 {
            s.step(0.02);
            if k > 10 {
                let st = s.proj.residual(&s.g);
                worst = worst.max(st.max_div_after / st.max_d.max(1e-9));
            }
        }
        println!("plume 64^3, 1 x V(2,2) per step, coarse_damp {damp}: worst max|div|/max|D| over steps 10..40 = {worst:.3e}");
        res.push(worst);
    }
    assert!(res[1] < 0.2, "{}", res[1]);
}

/// Regression test for the multigrid coarse labels with INTERIOR AIR cells (a free surface). The coarse cell used to be
/// FLUID whenever any child was FLUID, which hides the Dirichlet condition inside the coarse cell: the plain V-cycle then
/// multiplied the residual by about 10 per cycle (measured: 7e-2, 5e-1, 4.8, 46, ... of |D|) and every warm-started
/// liquid step blew up. A coarse cell with any AIR child is now AIR (the free surface stays a Dirichlet boundary).
#[test]
fn multigrid_contracts_with_interior_air() {
    let Some(gpu) = gpu() else { return };
    let dims = [32u32, 32, 32];
    let [nx, ny, nz] = dims.map(|d| d as usize);
    // liquid: a pool (y < 9), a floating blob, a ledge; everything else air; closed borders; uniform density
    let lab = |x: usize, y: usize, z: usize| -> u32 {
        let (fx, fy, fz) = (x as f32 - 16.0, y as f32 - 22.0, z as f32 - 16.0);
        if y < 9 || (fx * fx + fy * fy + fz * fz).sqrt() < 5.0 || (y < 14 && x > 20 && z < 10) {
            FLUID
        } else {
            AIR
        }
    };
    let mut g = MacBuffers::new(&gpu, dims);
    g.singular = false;
    let ci = |x: usize, y: usize, z: usize| x + nx * (y + ny * z);
    let mut l = vec![AIR; nx * ny * nz];
    for z in 0..nz {
        for y in 0..ny {
            for x in 0..nx {
                l[ci(x, y, z)] = lab(x, y, z);
            }
        }
    }
    let fc = face_counts(dims);
    let mut rng = Lcg(5);
    let d = [nx, ny, nz];
    let mut bs = [
        vec![0.0f32; fc[0]],
        vec![0.0f32; fc[1]],
        vec![0.0f32; fc[2]],
    ];
    let mut vs = [
        vec![0.0f32; fc[0]],
        vec![0.0f32; fc[1]],
        vec![0.0f32; fc[2]],
    ];
    for a in 0..3 {
        let mut m = d;
        m[a] += 1;
        for z in 0..m[2] {
            for y in 0..m[1] {
                for x in 0..m[0] {
                    let c = [x, y, z];
                    let fi = x + m[0] * (y + m[1] * z);
                    if c[a] > 0 && c[a] < d[a] {
                        let mut lo = c;
                        lo[a] -= 1;
                        if l[ci(lo[0], lo[1], lo[2])] == FLUID || l[ci(x, y, z)] == FLUID {
                            bs[a][fi] = 1.0;
                            vs[a][fi] = 2.0 * (rng.next() - 0.5);
                        }
                    }
                }
            }
        }
    }
    gpu.upload(&g.label, &l);
    gpu.upload(&g.bx, &bs[0]);
    gpu.upload(&g.by, &bs[1]);
    gpu.upload(&g.bz, &bs[2]);
    gpu.upload(&g.u, &vs[0]);
    gpu.upload(&g.v, &vs[1]);
    gpu.upload(&g.w, &vs[2]);
    let mut p = Projection::with_pipes(&gpu, &pipes().unwrap(), dims, ProjectionKind::Exact);
    p.coarse_damp = 1.0;
    let mut enc = gpu.device.create_command_encoder(&Default::default());
    p.encode_divergence(&mut enc, &g);
    gpu.queue.submit([enc.finish()]);
    let n = g.n_cells();
    let mut norms = vec![p.residual(&g).l2_d];
    for k in 1..=6u32 {
        gpu.upload(&g.q, &vec![0.0f32; n]);
        p.set_kind(ProjectionKind::Multigrid {
            vcycles: k,
            pre: 2,
            post: 2,
        });
        let mut enc = gpu.device.create_command_encoder(&Default::default());
        p.encode_solve(&mut enc, &g);
        gpu.queue.submit([enc.finish()]);
        norms.push(p.residual(&g).l2_residual);
    }
    println!(
        "interior AIR, plain V(2,2) cycles: residual / |D| = {:?}",
        norms.iter().map(|v| v / norms[0]).collect::<Vec<_>>()
    );
    assert!(
        norms.windows(2).all(|w| w[1] < w[0]),
        "the V-cycle diverges next to interior AIR cells: {norms:?}"
    );
    assert!(norms[6] < 1e-3 * norms[0]);
}
