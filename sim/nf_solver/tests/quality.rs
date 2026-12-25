mod common;
use common::*;
use nf_core::Gpu;
use nf_solver::*;
use std::sync::Arc;

/// asymptotic convergence factor of `vcycles` cycles V(2,2) with the given tuning (plain cycle, `coarse_damp` 1)
fn mg_factor_t(
    gpu: &Arc<Gpu>,
    rho: impl Fn(usize, usize, usize) -> f32 + Copy,
    open: [bool; 6],
    dims: [u32; 3],
    tuning: ProjectionTuning,
) -> (Vec<f64>, f64) {
    let g = make_case(gpu, dims, rho, open, 1.0, 11);
    let pipes = pipes().unwrap();
    let mut p = Projection::with_pipes(gpu, &pipes, dims, ProjectionKind::Exact);
    p.coarse_damp = 1.0;
    let mut enc = gpu.device.create_command_encoder(&Default::default());
    p.encode_divergence(&mut enc, &g);
    gpu.queue.submit([enc.finish()]);
    let n = g.n_cells();
    let mut norms = vec![p.residual(&g).l2_d];
    p.set_tuning(tuning);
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
    let m = (1..norms.len())
        .take_while(|&k| norms[k] > 1e-5 * norms[0])
        .last()
        .unwrap()
        .max(2);
    let f = (norms[m] / norms[1]).powf(1.0 / (m - 1) as f64);
    (norms, f)
}

fn cases() -> Vec<(
    &'static str,
    Box<dyn Fn(usize, usize, usize) -> f32>,
    [bool; 6],
)> {
    let open = [false, false, false, true, false, false];
    vec![
        ("constant", Box::new(|_, _, _| 1.0), open),
        (
            "layered 1:100",
            Box::new(|_, y, _| if y < 20 { 100.0 } else { 1.0 }),
            open,
        ),
        (
            "checker 1:100 (8-cell blocks)",
            Box::new(|x, y, z| {
                if ((x / 8) + (y / 8) + (z / 8)) % 2 == 0 {
                    100.0
                } else {
                    1.0
                }
            }),
            open,
        ),
    ]
}

// ------------------------------------------------------------------------------------------ helpers

fn plume(gpu: &Arc<Gpu>, n: u32, q: QualitySettings) -> FluidSystem {
    let mut s = scenes::smoke_plume(gpu, [n, n, n]);
    s.cfg.substeps = Some(1);
    s.cfg.vorticity = 0.0;
    s.set_quality(q);
    s
}
fn species_l1(a: &FluidSystem, b: &FluidSystem) -> f64 {
    let (ca, cb) = (a.read_species(), b.read_species());
    ca.iter()
        .zip(&cb)
        .map(|(x, y)| (x[0] - y[0]).abs() as f64)
        .sum::<f64>()
        / ca.iter().map(|x| x[0] as f64).sum::<f64>().max(1e-9)
}
fn max_diff(a: &FluidSystem, b: &FluidSystem) -> (f32, f32) {
    let (ca, cb) = (a.read_species(), b.read_species());
    let ds = ca
        .iter()
        .zip(&cb)
        .map(|(x, y)| (0..4).map(|k| (x[k] - y[k]).abs()).fold(0.0, f32::max))
        .fold(0.0, f32::max);
    let (va, vb) = (a.read_velocity(), b.read_velocity());
    let mut dv = 0.0f32;
    for k in 0..3 {
        dv = va[k]
            .iter()
            .zip(&vb[k])
            .map(|(x, y)| (x - y).abs())
            .fold(dv, f32::max);
    }
    (ds, dv)
}
fn div_ratio(s: &FluidSystem) -> f64 {
    let r = s.proj.residual(&s.g);
    (r.max_div_after / r.max_d.max(1e-12)) as f64
}
fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}
fn ke(s: &FluidSystem) -> f64 {
    s.speed_field()
        .iter()
        .map(|x| 0.5 * (*x as f64).powi(2))
        .sum()
}

// ------------------------------------------------------------------------------------------ 1 culling

#[test]
fn culling_equals_full_step_when_nothing_is_skipped() {
    let Some(gpu) = gpu() else { return };
    // thresholds 0 and a dilation covering the whole grid: every tile active, the culled kernels must reproduce the full step exactly
    let mut q = QualitySettings::default();
    q.cull = Some(CullSettings {
        species_eps: 0.0,
        speed_eps: 0.0,
        dilation_tiles: 8,
        margin: 0.0,
    });
    let (mut a, mut b) = (
        plume(&gpu, 48, QualitySettings::default()),
        plume(&gpu, 48, q),
    );
    for _ in 0..25 {
        a.step(0.02);
        b.step(0.02);
    }
    let (ds, dv) = max_diff(&a, &b);
    let (act, nt) = b.active_tiles().unwrap();
    println!("cull all tiles: active {act}/{nt}, max |dspecies| {ds:e}, max |dvel| {dv:e}");
    assert_eq!(act, nt);
    assert!(ds == 0.0 && dv == 0.0, "{ds} {dv}");
}

#[test]
fn culling_with_generous_dilation_matches_full_step_within_1e5() {
    let Some(gpu) = gpu() else { return };
    let mut q = QualitySettings::default();
    q.cull = Some(CullSettings {
        species_eps: 1e-6,
        speed_eps: 1e-2,
        dilation_tiles: 2,
        margin: 0.0,
    });
    let (mut a, mut b) = (
        plume(&gpu, 96, QualitySettings::default()),
        plume(&gpu, 96, q),
    );
    for _ in 0..20 {
        a.step(0.02);
        b.step(0.02);
    }
    let (ds, dv) = max_diff(&a, &b);
    let (act, nt) = b.active_tiles().unwrap();
    println!("cull 96^3 plume, 20 steps: active {act}/{nt} tiles ({:.0} %), max |dspecies| {ds:.2e}, max |dvel| {dv:.2e}", 100.0 * act as f64 / nt as f64);
    assert!(act < nt * 9 / 10, "nothing was culled: {act}/{nt}");
    assert!(ds < 1e-5 && dv < 1e-5, "{ds} {dv}");
}

#[test]
fn culling_speeds_up_the_sparse_plume() {
    let Some(gpu) = gpu() else { return };
    if !gpu.timestamps {
        return;
    }
    let mut q = QualitySettings::default();
    q.cull = Some(CullSettings {
        species_eps: 1e-3,
        speed_eps: 1e9,
        dilation_tiles: 1,
        margin: 0.0,
    });
    let (mut a, mut b) = (
        plume(&gpu, 128, QualitySettings::default()),
        plume(&gpu, 128, q),
    );
    // interleave so both see the same GPU conditions
    let (mut fa, mut fb, mut ta, mut tb) = (vec![], vec![], vec![], vec![]);
    for i in 0..70 {
        let (sa, sb) = (a.step_timed(0.02), b.step_timed(0.02));
        if i >= 30 {
            fa.push(sa.advect_ms + sa.cells_faces_ms);
            fb.push(sb.advect_ms + sb.cells_faces_ms + sb.tiles_ms);
            ta.push(sa.total_ms);
            tb.push(sb.total_ms);
        }
    }
    let (act, nt) = b.active_tiles().unwrap();
    let (fa, fb, ta, tb) = (median(fa), median(fb), median(ta), median(tb));
    println!("128^3 sparse plume: advect+cells(+tile marking) full {fa:.3} ms, culled {fb:.3} ms ({:.1}x); whole step {ta:.3} -> {tb:.3} ms ({:.2}x); active tiles {act}/{nt} ({:.0} %); species L1 error vs full {:.2e}", fa / fb, ta / tb, 100.0 * act as f64 / nt as f64, species_l1(&a, &b));
    assert!(act * 3 < nt, "{act}/{nt}");
    assert!(fb < 0.6 * fa, "{fb} vs {fa}");
}

// ------------------------------------------------------------------------------------------ 2 f16

#[test]
fn f16_reads_accuracy() {
    let Some(gpu) = gpu() else { return };
    let dims = [32u32, 32, 32];
    let dx = 1.0 / 32.0;
    let swirl = |p: [f32; 3]| {
        let (x, y, z) = (
            p[0] * std::f32::consts::PI,
            p[1] * std::f32::consts::PI,
            p[2] * std::f32::consts::PI,
        );
        [
            1.5 * x.sin() * y.cos() * z.cos(),
            -0.75 * x.cos() * y.sin() * z.cos(),
            -0.75 * x.cos() * y.cos() * z.sin(),
        ]
    };
    let mut res = vec![];
    for (name, f16) in [
        ("f32", F16Reads::default()),
        (
            "f16 velocity",
            F16Reads {
                velocity: true,
                species: false,
            },
        ),
        (
            "f16 species",
            F16Reads {
                velocity: false,
                species: true,
            },
        ),
        (
            "f16 both",
            F16Reads {
                velocity: true,
                species: true,
            },
        ),
    ] {
        let mut cfg = FluidConfig::new(dims, dx);
        let mut sp = Species::new("dye", 1.0);
        sp.extinction = 1.0;
        cfg.species = vec![sp];
        cfg.gravity = [0.0; 3];
        cfg.projection = ProjectionKind::Multigrid {
            vcycles: 2,
            pre: 2,
            post: 2,
        };
        cfg.quality.f16 = f16;
        let mut s = FluidSystem::new(&gpu, cfg);
        let c: Vec<[f32; 4]> = (0..s.n_cells())
            .map(|i| {
                let (x, y, z) = (i % 32, (i / 32) % 32, i / 1024);
                let r = ((x as f32 - 11.0).powi(2)
                    + (y as f32 - 16.0).powi(2)
                    + (z as f32 - 16.0).powi(2))
                .sqrt();
                [(1.0 - (r - 6.0) / 2.0).clamp(0.0, 1.0), 0.0, 0.0, 0.0]
            })
            .collect();
        s.upload_species(&c);
        s.set_velocity(swirl);
        let m0 = s.species_totals()[0];
        for _ in 0..100 {
            s.step(0.02);
        }
        let drift = ((s.species_totals()[0] - m0) / m0).abs();
        res.push((name, s.read_species(), drift, div_ratio(&s)));
    }
    for (name, c, drift, dv) in &res {
        let l1: f64 = c
            .iter()
            .zip(&res[0].1)
            .map(|(a, b)| (a[0] - b[0]).abs() as f64)
            .sum::<f64>()
            / res[0].1.iter().map(|x| x[0] as f64).sum::<f64>();
        println!("{name:14} mass drift {drift:.2e}  div/|D| {dv:.2e}  species L1 vs f32 {l1:.2e}");
        if *name != "f32" {
            assert!(l1 < 2e-2, "{name}: {l1}");
            assert!(*drift < 5e-3, "{name}: {drift}");
        }
    }
}

// ------------------------------------------------------------------------------------------ 3 projection tuning

#[test]
fn w_cycle_repairs_the_checkerboard_case() {
    let Some(gpu) = gpu() else { return };
    let cs = cases();
    let w1 = ProjectionTuning {
        cycle: CycleKind::W { levels: 1 },
        ..Default::default()
    };
    let w2 = ProjectionTuning {
        cycle: CycleKind::W { levels: 2 },
        ..Default::default()
    };
    let mut out = vec![];
    for (name, rho, open) in &cs {
        let (_, fv) = mg_factor_t(
            &gpu,
            |x, y, z| rho(x, y, z),
            *open,
            [64, 64, 64],
            ProjectionTuning::default(),
        );
        let (_, f1) = mg_factor_t(
            &gpu,
            |x, y, z| rho(x, y, z),
            *open,
            [64, 64, 64],
            w1.clone(),
        );
        let (_, f2) = mg_factor_t(
            &gpu,
            |x, y, z| rho(x, y, z),
            *open,
            [64, 64, 64],
            w2.clone(),
        );
        println!("{name:32} V {fv:.3}  W(1 level) {f1:.3}  W(2 levels) {f2:.3}");
        out.push((fv, f1, f2));
    }
    assert!(
        (out[0].0 - 0.165).abs() < 0.01,
        "V constant factor changed: {}",
        out[0].0
    );
    assert!(
        (out[2].0 - 0.685).abs() < 0.01,
        "V checkerboard factor changed: {}",
        out[2].0
    );
    // layered case stays <= 0.2 with the W cycle, the checkerboard drops from 0.685
    assert!(out[1].1 <= 0.2 && out[1].2 <= 0.2, "{:?}", out[1]);
    assert!(out[2].1 < 0.3 && out[2].2 < 0.2, "{:?}", out[2]);
}

#[test]
fn early_out_gate_is_exact_without_trigger_and_stops_when_converged() {
    let Some(gpu) = gpu() else { return };
    let dims = [48u32, 48, 48];
    let rho = |_: usize, y: usize, _: usize| if y < 16 { 50.0 } else { 1.0 };
    let open = [false, false, false, true, false, false];
    let run = |tuning: ProjectionTuning, cycles: u32| -> ProjectionStats {
        let g = make_case(&gpu, dims, rho, open, 1.0, 5);
        let mut p = Projection::with_pipes(
            &gpu,
            &pipes().unwrap(),
            dims,
            ProjectionKind::Multigrid {
                vcycles: cycles,
                pre: 2,
                post: 2,
            },
        );
        p.coarse_damp = 1.0;
        p.set_tuning(tuning);
        let mut enc = gpu.device.create_command_encoder(&Default::default());
        p.encode(&mut enc, &g).unwrap();
        gpu.queue.submit([enc.finish()]);
        p.residual(&g)
    };
    let plain6 = run(ProjectionTuning::default(), 6);
    let never = run(
        ProjectionTuning {
            early_out: Some(1e-20),
            ..Default::default()
        },
        6,
    );
    assert_eq!(
        plain6.l2_residual, never.l2_residual,
        "an untriggered gate must not change the result"
    );
    let stopped = run(
        ProjectionTuning {
            early_out: Some(0.1),
            ..Default::default()
        },
        6,
    );
    let one = run(ProjectionTuning::default(), 1);
    let rel = |s: &ProjectionStats| s.l2_residual / s.l2_d;
    println!(
        "residual/|D|: 6 cycles {:.2e}, 1 cycle {:.2e}, gated(0.1) of 6 {:.2e}",
        rel(&plain6),
        rel(&one),
        rel(&stopped)
    );
    assert!(rel(&stopped) <= 0.1, "{}", rel(&stopped));
    assert!(
        rel(&stopped) > 10.0 * rel(&plain6),
        "the gate did not stop early"
    );
}

fn project_ratio(
    gpu: &Arc<Gpu>,
    kind: ProjectionKind,
    t: ProjectionTuning,
    steps: usize,
) -> (f64, usize) {
    let mut s = plume(gpu, 64, QualitySettings::default());
    s.set_projection(kind);
    let mut q = QualitySettings::default();
    q.projection = t;
    s.set_quality(q);
    let mut acc = vec![];
    for i in 0..steps {
        s.step(0.02);
        if i >= steps - 10 {
            acc.push(div_ratio(&s));
        }
    }
    (
        acc.iter().sum::<f64>() / acc.len() as f64,
        s.dispatch_counts()[4],
    )
}

#[test]
fn projection_modes_trade_divergence_for_work() {
    let Some(gpu) = gpu() else { return };
    let mg = |v| ProjectionKind::Multigrid {
        vcycles: v,
        pre: 2,
        post: 2,
    };
    let d = ProjectionTuning::default;
    let (base, nd_base) = project_ratio(&gpu, mg(2), d(), 40);
    let (one, nd_one) = project_ratio(&gpu, mg(1), d(), 40);
    let (zero, _) = project_ratio(
        &gpu,
        mg(1),
        ProjectionTuning {
            warm_start: WarmStart::Zero,
            ..d()
        },
        40,
    );
    let (half, nd_half) = project_ratio(
        &gpu,
        mg(1),
        ProjectionTuning {
            half_res: Some(HalfRes {
                vcycles: 2,
                post: 1,
            }),
            ..d()
        },
        40,
    );
    let (w1, nd_w1) = project_ratio(
        &gpu,
        mg(2),
        ProjectionTuning {
            cycle: CycleKind::W { levels: 1 },
            ..d()
        },
        40,
    );
    let (lag0, _) = project_ratio(&gpu, mg(2), ProjectionTuning { lag: 2, ..d() }, 41);
    let (lag2, _) = project_ratio(
        &gpu,
        mg(2),
        ProjectionTuning {
            lag: 2,
            lag_sweeps: 2,
            ..d()
        },
        41,
    );
    println!("64^3 plume, mean div/|D| over 10 steps (dispatches): 2xV22 {base:.2e} ({nd_base}), 1xV22 {one:.2e} ({nd_one}), 1xV22 zero start {zero:.2e}, half-res(2 coarse cycles, 1 post) {half:.2e} ({nd_half}), 2xW22 {w1:.2e} ({nd_w1}), lag 2 {lag0:.2e}, lag 2 + 2 sweeps {lag2:.2e}");
    assert!(one > base && one < 0.2, "{one} {base}");
    assert!(
        zero > one,
        "a cold start must be worse than the warm start: {zero} vs {one}"
    );
    assert!(half < 0.5 && nd_half < nd_base);
    assert!(
        w1 < base,
        "W cycle must reduce the divergence: {w1} vs {base}"
    );
    assert!(lag0 > 5.0 * base && lag2 < lag0, "{lag0} {lag2}");
    // extrapolating the warm start is measured and NOT an improvement on the plume (documented in SETTINGS.md)
    let (extra, _) = project_ratio(
        &gpu,
        mg(1),
        ProjectionTuning {
            warm_start: WarmStart::Extrapolated(1.0),
            ..d()
        },
        40,
    );
    println!("1xV22 extrapolated warm start {extra:.2e}");
    assert!(extra > one);
}

// ------------------------------------------------------------------------------------------ 4 sim rate

#[test]
fn sim_clock_runs_the_right_number_of_steps() {
    let mut c = SimClock::new(SimRate { hz: 30.0 });
    let mut steps = 0;
    let mut last_alpha = 0.0;
    // 60 fps render: one step every other frame
    for _ in 0..120 {
        let (n, a) = c.advance(1.0 / 60.0);
        steps += n;
        last_alpha = a;
        assert!((0.0..=1.0).contains(&a));
    }
    println!("120 render frames at 60 fps, sim 30 Hz: {steps} steps, last alpha {last_alpha:.2}");
    assert!((59..=60).contains(&steps), "{steps}");
    // a long hitch is capped
    let (n, _) = c.advance(5.0);
    assert_eq!(n, c.max_steps);
}

#[test]
fn state_blend_at_half_is_the_mean() {
    let Some(gpu) = gpu() else { return };
    let mut s = plume(&gpu, 32, QualitySettings::default());
    for _ in 0..10 {
        s.step(0.02);
    }
    let n = s.n_cells();
    let mut blend = StateBlend::new(&gpu, 4 * n as u32);
    s.step_blended(&blend, 0.02);
    let prev: Vec<f32> = gpu.read(blend.previous(), 4 * n);
    let cur: Vec<f32> = gpu.read(&s.c, 4 * n);
    let mut check = |alpha: f32| -> f32 {
        let mut enc = gpu.device.create_command_encoder(&Default::default());
        blend.blend(&mut enc, &s.c, alpha);
        gpu.queue.submit([enc.finish()]);
        let out: Vec<f32> = gpu.read(blend.output(), 4 * n);
        out.iter()
            .zip(prev.iter().zip(&cur))
            .map(|(o, (p, c))| (o - (p + alpha * (c - p))).abs())
            .fold(0.0, f32::max)
    };
    let differ = prev.iter().zip(&cur).filter(|(a, b)| a != b).count();
    let e5 = check(0.5);
    let e0 = check(0.0);
    let e1 = check(1.0);
    println!("{differ} of {} values differ between the two states; max error of the blend: t=0.5 {e5:e}, t=0 {e0:e}, t=1 {e1:e}", prev.len());
    assert!(differ > 100);
    assert!(e5 < 1e-7 && e0 == 0.0 && e1 < 1e-7);
    // the t=0.5 field really is the mean of the two states
    let mut enc = gpu.device.create_command_encoder(&Default::default());
    blend.blend(&mut enc, &s.c, 0.5);
    gpu.queue.submit([enc.finish()]);
    let out: Vec<f32> = gpu.read(blend.output(), 4 * n);
    let worst = out
        .iter()
        .zip(prev.iter().zip(&cur))
        .map(|(o, (p, c))| (o - 0.5 * (p + c)).abs())
        .fold(0.0, f32::max);
    assert!(worst < 1e-7, "{worst}");
}

// ------------------------------------------------------------------------------------------ 5 scaling

struct Counting {
    inner: TrilinearUpsampler,
    calls: std::rc::Rc<std::cell::Cell<u32>>,
}
impl Upsampler for Counting {
    fn upsample(
        &mut self,
        enc: &mut wgpu::CommandEncoder,
        src: &wgpu::Buffer,
        sd: [u32; 3],
        dst: &wgpu::Buffer,
        dd: [u32; 3],
        ch: u32,
    ) {
        self.calls.set(self.calls.get() + 1);
        self.inner.upsample(enc, src, sd, dst, dd, ch);
    }
}

#[test]
fn scaled_fluid_hook_and_trilinear_resample() {
    let Some(gpu) = gpu() else { return };
    // resampling a linear ramp is exact away from the border, a constant is exact everywhere
    let mut cfg = FluidConfig::new([32, 32, 32], 1.0 / 32.0);
    cfg.species = vec![Species::new("dye", 1.0)];
    cfg.gravity = [0.0; 3];
    cfg.quality.sim_scale = 2;
    let calls = std::rc::Rc::new(std::cell::Cell::new(0));
    let mut sf = ScaledFluid::with_upsampler(
        &gpu,
        cfg,
        Box::new(Counting {
            inner: TrilinearUpsampler::new(&gpu),
            calls: calls.clone(),
        }),
    );
    assert_eq!(sf.sim.cfg.dims, [16, 16, 16]);
    assert!((sf.sim.cfg.dx - 2.0 / 32.0).abs() < 1e-9);
    let c: Vec<[f32; 4]> = (0..16 * 16 * 16)
        .map(|i| [((i % 16) as f32 + 0.5) / 16.0, 0.25, 0.0, 0.0])
        .collect();
    sf.sim.upload_species(&c);
    sf.resample();
    assert_eq!(
        calls.get(),
        2,
        "the hook runs for the species (4 channels) and the extinction (1)"
    );
    let r = sf.read_species();
    let mut worst = 0.0f32;
    let mut worst_c = 0.0f32;
    for (i, v) in r.iter().enumerate() {
        let x = i % 32;
        worst_c = worst_c.max((v[1] - 0.25).abs());
        if (1..31).contains(&x) {
            worst = worst.max((v[0] - (x as f32 + 0.5) / 32.0).abs());
        }
    }
    println!("trilinear x2: ramp error {worst:.2e} (interior), constant error {worst_c:.2e}");
    assert!(worst < 1e-6 && worst_c < 1e-6);
}

#[test]
fn scaled_plume_error_and_cost() {
    let Some(gpu) = gpu() else { return };
    let mut full = scenes::smoke_plume(&gpu, [64, 64, 64]);
    full.cfg.substeps = Some(1);
    let mut cfg = scenes::smoke_plume(&gpu, [64, 64, 64]).cfg.clone();
    cfg.substeps = Some(1);
    cfg.quality.sim_scale = 2;
    let mut sc = ScaledFluid::new(&gpu, cfg);
    for _ in 0..60 {
        full.step(0.02);
        sc.step(0.02);
    }
    let (a, b) = (full.read_species(), sc.read_species());
    let l1: f64 = a
        .iter()
        .zip(&b)
        .map(|(x, y)| (x[0] - y[0]).abs() as f64)
        .sum::<f64>()
        / a.iter().map(|x| x[0] as f64).sum::<f64>();
    let (ma, mb): (f64, f64) = (
        a.iter().map(|x| x[0] as f64).sum(),
        b.iter().map(|x| x[0] as f64).sum::<f64>() / 1.0,
    );
    println!("64^3 plume vs simulated at 32^3 + trilinear: species L1 error {l1:.3}, total smoke {ma:.0} (full) vs {mb:.0} (scaled, in render cells)");
    assert!(l1 < 0.6, "{l1}");
    assert!((mb / ma - 1.0).abs() < 0.15, "{}", mb / ma);
    assert!(b.iter().all(|v| v.iter().all(|x| x.is_finite())));
}

// ------------------------------------------------------------------------------------------ 6 advection and turbulence

/// A smooth blob carried round by a rigid rotation (open box, no gravity, same-density dye): returns
/// (L1 error against the analytic rotated blob / mass, peak value) after a quarter turn.
fn rotation(
    gpu: &Arc<Gpu>,
    vs: AdvectionScheme,
    ss: AdvectionScheme,
    aq: AdvectionQuality,
    dt: f32,
) -> (f64, f32) {
    let n = 48u32;
    let dx = 1.0 / n as f32;
    let mut cfg = FluidConfig::new([n; 3], dx);
    let mut sp = Species::new("dye", 1.0);
    sp.extinction = 1.0;
    cfg.species = vec![sp];
    cfg.gravity = [0.0; 3];
    cfg.substeps = Some(1);
    cfg.velocity_scheme = vs;
    cfg.species_scheme = ss;
    cfg.quality.advection = aq;
    cfg.projection = ProjectionKind::Multigrid {
        vcycles: 2,
        pre: 2,
        post: 2,
    };
    let mut s = FluidSystem::new(gpu, cfg);
    let (cx, cz) = (0.5f32, 0.5f32);
    let om = std::f32::consts::FRAC_PI_2; // rad/s
    let blob = |ang: f32, i: usize| -> f32 {
        let (x, y, z) = (i % 48, (i / 48) % 48, i / (48 * 48));
        let (px, py, pz) = (
            (x as f32 + 0.5) * dx - cx,
            (y as f32 + 0.5) * dx - 0.5,
            (z as f32 + 0.5) * dx - cz,
        );
        // centre starts at (+0.22, 0, 0) from the axis and rotates by `ang`
        let (bx, bz) = (0.22 * ang.cos(), 0.22 * ang.sin());
        let r = ((px - bx).powi(2) + py.powi(2) + (pz - bz).powi(2)).sqrt();
        (1.0 - (r - 0.08) / (2.0 * dx)).clamp(0.0, 1.0)
    };
    let c: Vec<[f32; 4]> = (0..s.n_cells())
        .map(|i| [blob(0.0, i), 0.0, 0.0, 0.0])
        .collect();
    s.upload_species(&c);
    // azimuthal (hence solenoidal) velocity: rigid rotation for r < 0.3, tapering to rest at r = 0.45 (closed box)
    s.set_velocity(|p| {
        let (rx, rz) = (p[0] - cx, p[2] - cz);
        let r = (rx * rx + rz * rz).sqrt();
        let w = if r < 0.3 {
            1.0
        } else if r < 0.45 {
            (0.5 * std::f32::consts::PI * (r - 0.3) / 0.15)
                .cos()
                .powi(2)
        } else {
            0.0
        };
        [-om * rz * w, 0.0, om * rx * w]
    });
    for _ in 0..(1.0 / dt).round() as usize {
        s.step(dt);
    }
    let out = s.read_species();
    let mass: f64 = (0..out.len()).map(|i| blob(om * 1.0, i) as f64).sum();
    let err: f64 = (0..out.len())
        .map(|i| (out[i][0] - blob(om * 1.0, i)).abs() as f64)
        .sum::<f64>()
        / mass;
    (err, out.iter().map(|v| v[0]).fold(0.0, f32::max))
}

#[test]
fn advection_options_measured_on_a_rotating_blob() {
    let Some(gpu) = gpu() else { return };
    use AdvectionScheme::*;
    let d = AdvectionQuality::default();
    let (e_rk2, p_rk2) = rotation(&gpu, SemiLagrangian, SemiLagrangian, d, 0.02);
    let (e_eul, p_eul) = rotation(
        &gpu,
        SemiLagrangian,
        SemiLagrangian,
        AdvectionQuality {
            trace: TraceOrder::Euler,
            ..d
        },
        0.02,
    );
    let (e_rk3, p_rk3) = rotation(
        &gpu,
        SemiLagrangian,
        SemiLagrangian,
        AdvectionQuality {
            trace: TraceOrder::Rk3,
            ..d
        },
        0.02,
    );
    let (e_cub, p_cub) = rotation(
        &gpu,
        SemiLagrangian,
        SemiLagrangian,
        AdvectionQuality {
            interp: Interp::Cubic,
            ..d
        },
        0.02,
    );
    let (e_mc, p_mc) = rotation(&gpu, SemiLagrangian, MacCormack, d, 0.02);
    let (e_bf, p_bf) = rotation(&gpu, SemiLagrangian, Bfecc, d, 0.02);
    let big = |t: TraceOrder| {
        rotation(
            &gpu,
            SemiLagrangian,
            SemiLagrangian,
            AdvectionQuality { trace: t, ..d },
            0.1,
        )
        .0
    };
    let (b_eul, b_rk2, b_rk3) = (
        big(TraceOrder::Euler),
        big(TraceOrder::Rk2),
        big(TraceOrder::Rk3),
    );
    println!("quarter turn of a blob, 48^3, species scheme SL unless noted: L1 error / peak (dt 0.02, 0.35 cells per step)");
    println!("  RK2 (default) {e_rk2:.3} / {p_rk2:.3}, Euler {e_eul:.3} / {p_eul:.3}, RK3 {e_rk3:.3} / {p_rk3:.3}, cubic {e_cub:.3} / {p_cub:.3}, MacCormack {e_mc:.3} / {p_mc:.3}, BFECC {e_bf:.3} / {p_bf:.3}");
    println!("  trace order at dt 0.1 (1.7 cells per step): Euler {b_eul:.3}, RK2 {b_rk2:.3}, RK3 {b_rk3:.3}");
    assert!(
        (e_eul - e_rk2).abs() < 0.05 * e_rk2,
        "at CFL < 1 the trace order is not what limits the error"
    );
    // measured: interpolation diffusion, not the trace, limits the error here; trace order moves it by < 3 %
    assert!(
        (b_eul - b_rk2).abs() < 0.1 * b_rk2 && (b_rk3 - b_rk2).abs() < 0.1 * b_rk2,
        "{b_eul} {b_rk2} {b_rk3}"
    );
    assert!(
        p_cub > p_rk2 + 0.02,
        "cubic keeps the peak: {p_cub} vs {p_rk2}"
    );
    assert!(e_cub < e_rk2, "cubic {e_cub} vs linear {e_rk2}");
    assert!(p_mc > p_rk2 && p_bf > p_rk2, "MacCormack / BFECC sharpen");
}

/// grid-scale roughness of the vertical velocity inside the smoke (mean |second difference along x| / mean |v|)
fn roughness(s: &FluidSystem) -> f64 {
    let v = s.read_velocity();
    let c = s.read_species();
    let d = s.cfg.dims.map(|x| x as usize);
    let (mut r, mut m) = (0.0f64, 0.0f64);
    for z in 1..d[2] - 1 {
        for y in 1..d[1] - 1 {
            for x in 1..d[0] - 1 {
                if c[x + d[0] * (y + d[1] * z)][0] > 0.05 {
                    let f = |xx: usize| v[1][xx + d[0] * (y + (d[1] + 1) * z)] as f64;
                    r += (f(x + 1) - 2.0 * f(x) + f(x - 1)).abs();
                    m += f(x).abs();
                }
            }
        }
    }
    r / m.max(1e-9)
}

#[test]
fn velocity_maccormack_stripes_are_measurable_and_reducible() {
    let Some(gpu) = gpu() else { return };
    use AdvectionScheme::*;
    let run = |vs, mc: f32| {
        let mut s = scenes::hot_plume(&gpu, [64, 64, 64]);
        s.cfg.substeps = Some(1);
        s.cfg.velocity_scheme = vs;
        s.cfg.quality.advection.mc_strength = mc;
        for _ in 0..150 {
            s.step(0.02);
        }
        roughness(&s)
    };
    let (sl, mc1, mc05, bf) = (
        run(SemiLagrangian, 1.0),
        run(MacCormack, 1.0),
        run(MacCormack, 0.5),
        run(Bfecc, 1.0),
    );
    println!("hot plume 64^3 after 150 steps, grid-scale roughness of v: semi-Lagrangian {sl:.3}, MacCormack {mc1:.3}, MacCormack 0.5 {mc05:.3}, BFECC {bf:.3}");
    assert!(mc1 > 2.0 * sl, "the stripes: {mc1} vs {sl}");
    assert!(
        mc05 < 0.6 * mc1,
        "half strength reduces them: {mc05} vs {mc1}"
    );
}

#[test]
fn turbulence_stirs_the_plume_and_stays_deterministic() {
    let Some(gpu) = gpu() else { return };
    let run = |t: Option<Turbulence>| {
        let mut s = scenes::hot_plume(&gpu, [48, 48, 48]);
        s.cfg.substeps = Some(1);
        s.cfg.quality.turbulence = t;
        s.set_quality(s.cfg.quality.clone());
        for _ in 0..80 {
            s.step(0.02);
        }
        s
    };
    let off = run(None);
    let t = Turbulence {
        strength: 12.0,
        mask_fraction: 0.05,
        ..Default::default()
    };
    let on = run(Some(t));
    let on2 = run(Some(t));
    let (ke_off, ke_on) = (ke(&off), ke(&on));
    let (r_off, r_on) = (roughness(&off), roughness(&on));
    let (d_off, d_on) = (div_ratio(&off), div_ratio(&on));
    println!("hot plume 48^3, 80 steps: KE {ke_off:.1} -> {ke_on:.1} (x{:.2}), roughness {r_off:.3} -> {r_on:.3}, div/|D| {d_off:.2e} -> {d_on:.2e}", ke_on / ke_off);
    assert!(ke_on > 1.2 * ke_off);
    assert!(d_on < 5.0 * d_off.max(1e-3) && d_on < 0.2, "{d_on} {d_off}");
    assert!(on.read_species().iter().all(|v| v
        .iter()
        .all(|x| x.is_finite() && *x >= -1e-6 && *x <= 1.0 + 1e-5)));
    let (ds, dv) = max_diff(&on, &on2);
    assert!(ds == 0.0 && dv == 0.0, "turbulence must be deterministic");
    // the forcing field itself is solenoidal: with the mask off, a quiescent closed box stays divergence free after the step
    let mut cfg = FluidConfig::new([32, 32, 32], 1.0 / 32.0);
    cfg.gravity = [0.0; 3];
    cfg.substeps = Some(1);
    cfg.quality.turbulence = Some(Turbulence {
        species_mask: false,
        strength: 2.0,
        ..Default::default()
    });
    let mut s = FluidSystem::new(&gpu, cfg);
    for _ in 0..10 {
        s.step(0.02);
    }
    let e = ke(&s);
    let d = div_ratio(&s);
    println!("quiet box with unmasked turbulence: KE {e:.2}, div/|D| {d:.2e}");
    assert!(e > 1.0 && d < 0.05);
}

// ------------------------------------------------------------------------------------------ 7 presets

#[test]
fn presets_table_and_every_level_runs() {
    let Some(gpu) = gpu() else { return };
    assert_eq!(
        FluidPreset::of(QualityLevel::Faithful).quality,
        QualitySettings::default()
    );
    assert_eq!(
        FluidPreset::of(QualityLevel::Faithful).projection,
        ProjectionKind::Multigrid {
            vcycles: 2,
            pre: 2,
            post: 2
        }
    );
    let mut seen = vec![];
    for l in QualityLevel::ALL {
        let p = FluidPreset::of(l);
        let mut s = scenes::smoke_plume(&gpu, [48, 48, 48]);
        s.cfg.substeps = Some(1);
        s.set_projection(p.projection);
        s.set_quality(p.quality.clone());
        for _ in 0..30 {
            s.step(0.02);
        }
        let c = s.read_species();
        assert!(
            c.iter().all(|v| v
                .iter()
                .all(|x| x.is_finite() && *x >= -1e-5 && *x <= 1.0 + 1e-4)),
            "{l:?}"
        );
        assert!(c.iter().map(|v| v[0] as f64).sum::<f64>() > 10.0);
        seen.push(format!("{:?}{:?}", p.projection, p.quality));
        println!("{:9} div/|D| {:.2e}", l.name(), div_ratio(&s));
    }
    seen.sort();
    seen.dedup();
    assert_eq!(seen.len(), 5, "every level is a distinct setting");
}

// ------------------------------------------------------------------------------------------ 8 viscosity quality

#[test]
fn viscosity_iterations_converge_to_the_analytic_shear_decay() {
    let Some(gpu) = gpu() else { return };
    // u(y) = cos(pi y / H) in a box open in x, closed (free slip) in y and z decays as exp(-nu (pi/H)^2 t)
    let (n, nu, dt, steps) = (32u32, 0.05f32, 0.05f32, 20usize);
    let dx = 1.0 / n as f32;
    let analytic =
        (-(nu as f64) * (std::f64::consts::PI).powi(2) * (dt as f64 * steps as f64)).exp();
    let mut errs = vec![];
    for iters in [1u32, 4, 16, 64, 256] {
        let mut cfg = FluidConfig::new([n; 3], dx);
        cfg.gravity = [0.0; 3];
        cfg.ambient_viscosity = nu;
        cfg.viscosity_iters = iters;
        cfg.boundaries = Boundaries {
            open_lo: [true, false, false],
            open_hi: [true, false, false],
        };
        cfg.substeps = Some(1);
        let mut s = FluidSystem::new(&gpu, cfg);
        s.set_velocity(|p| [(std::f32::consts::PI * p[1]).cos(), 0.0, 0.0]);
        for _ in 0..steps {
            s.step(dt);
        }
        let u = s.read_velocity()[0].clone();
        let (mut num, mut den) = (0.0f64, 0.0f64);
        for y in 0..n as usize {
            let c = (std::f64::consts::PI * (y as f64 + 0.5) * dx as f64).cos();
            num += u[16 + (n as usize + 1) * (y + n as usize * 16)] as f64 * c;
            den += c * c;
        }
        let amp = num / den;
        errs.push((iters, (amp - analytic).abs() / analytic));
        println!("viscosity iterations {iters:4}: amplitude {amp:.4} vs analytic {analytic:.4} (relative error {:.3})", errs.last().unwrap().1);
    }
    assert!(
        errs[0].1 > 2.0 * errs[3].1,
        "more iterations must converge: {errs:?}"
    );
    assert!(errs[3].1 < 0.1 && errs[4].1 < 0.1, "{errs:?}");
}
