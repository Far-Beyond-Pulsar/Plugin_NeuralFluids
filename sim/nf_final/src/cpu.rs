//! (12) Where a step's CPU time goes, and the whole loop it limits. Gas (plume with sphere, Faithful, one sub-step) and
//! liquid (dam break, Faithful: 8 particles per cell, 2 sub-steps) at 64^3 and 128^3:
//! * `counts`: compute passes, `set_pipeline`, `set_bind_group`, dispatches, copies and clears of one step (a counting
//!   `nf_core::Encoder` over the real encoder);
//! * `record_us`: CPU time of `begin_submit` + `encode_step` into a real `wgpu::CommandEncoder`, `finish_us` and
//!   `submit_us` after it, one step per submission, pipelined (at most 2 submissions in flight, no per-step sync);
//!   `record4_us`: the same per step with 4 steps in one submission (an engine frame that owes several steps);
//! * `nf_us`: the solver's own share of the recording (parameter slots, bind-group lookups, uploads) measured with an
//!   encoder that records nothing; the rest of `record_us` is wgpu's;
//! * `gpu_ms`: GPU time of one step from timestamps (synced, one step per submission) and, for the gas, by stage;
//! * `loop`: the whole loop, the simulation stepped at 60 Hz of wall time (all of a frame's steps in one submission) and
//!   the 960x540 render (1 spp) on every frame, at most 2 frames in flight; `loop_every_frame`: one step every frame.
//!
//! The CSV is `cpu_profile.csv`, or `<NF_CPU_TAG>.csv` (an A/B run of two builds writes two files).
use crate::render::cam;
use crate::*;
use nf_core::{ComputeRecorder, Encoder};
use nf_liquid::{LiquidConfig, LiquidQuality, LiquidSystem};
use nf_render::*;
use nf_solver::*;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

static PASSES: AtomicU64 = AtomicU64::new(0);
static PIPES: AtomicU64 = AtomicU64::new(0);
static GROUPS: AtomicU64 = AtomicU64::new(0);
static DISPATCHES: AtomicU64 = AtomicU64::new(0);
static COPIES: AtomicU64 = AtomicU64::new(0);

fn bump(c: &AtomicU64) {
    c.fetch_add(1, Ordering::Relaxed);
}

/// The real encoder with every command counted.
struct Counting<'e>(&'e mut wgpu::CommandEncoder);
struct CountingPass<'p>(wgpu::ComputePass<'p>);

impl ComputeRecorder for CountingPass<'_> {
    fn set_pipeline(&mut self, p: &wgpu::ComputePipeline) {
        bump(&PIPES);
        self.0.set_pipeline(p)
    }
    fn set_bind_group(&mut self, i: u32, g: &wgpu::BindGroup, o: &[u32]) {
        bump(&GROUPS);
        self.0.set_bind_group(i, g, o)
    }
    fn dispatch(&mut self, x: u32, y: u32, z: u32) {
        bump(&DISPATCHES);
        self.0.dispatch_workgroups(x, y, z)
    }
    fn dispatch_indirect(&mut self, a: &wgpu::Buffer, o: u64) {
        bump(&DISPATCHES);
        self.0.dispatch_workgroups_indirect(a, o)
    }
}

impl Encoder for Counting<'_> {
    type Pass<'p>
        = CountingPass<'p>
    where
        Self: 'p;
    fn begin_compute(&mut self, label: &str) -> CountingPass<'_> {
        bump(&PASSES);
        CountingPass(self.0.begin_compute(label))
    }
    fn copy_buffer(&mut self, s: &wgpu::Buffer, so: u64, d: &wgpu::Buffer, d_o: u64, b: u64) {
        bump(&COPIES);
        self.0.copy_buffer_to_buffer(s, so, d, d_o, b)
    }
    fn clear_buffer(&mut self, b: &wgpu::Buffer, o: u64, s: Option<u64>) {
        bump(&COPIES);
        wgpu::CommandEncoder::clear_buffer(self.0, b, o, s)
    }
}

/// An encoder that records nothing (the solver's own CPU share).
struct Null;
struct NullPass;
impl ComputeRecorder for NullPass {
    fn set_pipeline(&mut self, _: &wgpu::ComputePipeline) {}
    fn set_bind_group(&mut self, _: u32, _: &wgpu::BindGroup, _: &[u32]) {}
    fn dispatch(&mut self, _: u32, _: u32, _: u32) {}
    fn dispatch_indirect(&mut self, _: &wgpu::Buffer, _: u64) {}
}
impl Encoder for Null {
    type Pass<'p> = NullPass;
    fn begin_compute(&mut self, _: &str) -> NullPass {
        NullPass
    }
    fn copy_buffer(&mut self, _: &wgpu::Buffer, _: u64, _: &wgpu::Buffer, _: u64, _: u64) {}
    fn clear_buffer(&mut self, _: &wgpu::Buffer, _: u64, _: Option<u64>) {}
}

enum Sys {
    Gas(Box<FluidSystem>),
    Liquid(Box<LiquidSystem>),
}

impl Sys {
    fn new(gpu: &Arc<Gpu>, liquid: bool, n: u32) -> Sys {
        if liquid {
            let dims = [n, n, n];
            let c = LiquidConfig::new(dims, 1.0 / n as f32).with_quality(LiquidQuality::Faithful);
            let mut s = LiquidSystem::new(gpu, c);
            let d = s.cfg.domain();
            s.seed_box([0.0; 3], [d[0] * 0.45, d[1] * 0.6, d[2]], 0, [0.0; 3]);
            Sys::Liquid(Box::new(s))
        } else {
            let mut s = scenes::smoke_plume(gpu, [n, n, n]);
            s.cfg.substeps = Some(1);
            Sys::Gas(Box::new(s))
        }
    }
    fn dt(&self) -> f32 {
        match self {
            Sys::Gas(_) => 0.02,
            Sys::Liquid(_) => 1.0 / 60.0,
        }
    }
    fn step(&mut self) {
        let dt = self.dt();
        match self {
            Sys::Gas(s) => s.step(dt),
            Sys::Liquid(s) => s.step(dt),
        }
    }
    fn begin_submit(&mut self) {
        match self {
            Sys::Gas(s) => s.begin_submit(),
            Sys::Liquid(s) => s.begin_submit(),
        }
    }
    fn encode<E: Encoder>(&mut self, enc: &mut E) {
        let dt = self.dt();
        match self {
            Sys::Gas(s) => s.encode_step(enc, dt).expect("projection"),
            Sys::Liquid(s) => s.encode_step(enc, dt),
        }
    }
    /// After the submission that carried the recorded steps (starts the non-blocking speed reads).
    fn after_submit(&mut self, gpu: &Gpu) {
        let _ = gpu.device.poll(wgpu::PollType::Poll);
    }
}

struct Flight {
    gpu: Arc<Gpu>,
    done: Arc<AtomicU64>,
    submitted: u64,
}
impl Flight {
    fn new(gpu: &Arc<Gpu>) -> Flight {
        Flight { gpu: gpu.clone(), done: Arc::new(AtomicU64::new(0)), submitted: 0 }
    }
    fn submit(&mut self, cb: wgpu::CommandBuffer) {
        self.gpu.queue.submit([cb]);
        self.submitted += 1;
        let d = self.done.clone();
        self.gpu.queue.on_submitted_work_done(move || {
            d.fetch_add(1, Ordering::AcqRel);
        });
    }
    fn mark(&mut self) {
        self.submitted += 1;
        let d = self.done.clone();
        self.gpu.queue.on_submitted_work_done(move || {
            d.fetch_add(1, Ordering::AcqRel);
        });
    }
    fn throttle(&self, lag: u64) {
        while self.submitted.saturating_sub(self.done.load(Ordering::Acquire)) > lag {
            let _ = self.gpu.device.poll(wgpu::PollType::Poll);
            std::thread::yield_now();
        }
    }
}

#[derive(Default)]
struct Res {
    counts: [f64; 5],
    nf_dispatches: f64,
    record_us: f64,
    finish_us: f64,
    submit_us: f64,
    wall_ms: f64,
    record4_us: f64,
    nf_us: f64,
    gpu_ms: f64,
    stages: Vec<(&'static str, f64)>,
    loop60: f64,
    loop_every: f64,
    loop_render: f64,
    loop_every_cpu: f64,
    loop_render_cpu: f64,
    render_gpu: f64,
    particles: f64,
}

/// One pipelined run of `steps` submissions of `per` steps each: (record, finish, submit) median microseconds per step
/// and wall milliseconds per step.
fn pipelined(gpu: &Arc<Gpu>, s: &mut Sys, steps: usize, per: usize) -> (f64, f64, f64, f64) {
    let mut fl = Flight::new(gpu);
    let (mut rec, mut fin, mut sub) = (vec![], vec![], vec![]);
    gpu.sync();
    let t0 = Instant::now();
    for _ in 0..steps {
        fl.throttle(2);
        let a = Instant::now();
        let mut enc = gpu.device.create_command_encoder(&Default::default());
        s.begin_submit();
        for _ in 0..per {
            s.encode(&mut enc);
        }
        let b = Instant::now();
        let cb = enc.finish();
        let c = Instant::now();
        fl.submit(cb);
        s.after_submit(gpu);
        let d = Instant::now();
        rec.push((b - a).as_secs_f64() * 1e6 / per as f64);
        fin.push((c - b).as_secs_f64() * 1e6 / per as f64);
        sub.push((d - c).as_secs_f64() * 1e6 / per as f64);
    }
    gpu.sync();
    let wall = t0.elapsed().as_secs_f64() * 1e3 / (steps * per) as f64;
    (pct(&rec, 0.5), pct(&fin, 0.5), pct(&sub, 0.5), wall)
}

/// Frames per second of the loop: `hz` simulation steps per second of wall time (0 = one step every frame), all of a
/// frame's steps in one submission, the render on every frame, at most 2 frames in flight.
fn whole_loop(gpu: &Arc<Gpu>, s: &mut Sys, r: &mut Renderer, n: u32, hz: f32, secs: f64) -> (f64, f64, f64) {
    let (w, h) = (960, 540);
    let mut scene;
    let gas_scene = matches!(s, Sys::Gas(_));
    if gas_scene {
        scene = Scene::new(cam(w, h, [1.0, 1.15, -3.0], [1.0, 1.0, 1.0], 0.7));
        scene.sun.dir = [0.5, 0.7, -0.4];
        scene.colliders.push(nf_render::Collider { shape: nf_render::Shape::Sphere { centre: [1.15, 1.1, 1.0], radius: 0.25 }, colour: [0.85, 0.25, 0.2], reflectivity: 0.2 });
    } else {
        scene = Scene::new(cam(w, h, [0.5, 0.75, -1.1], [0.5, 0.25, 0.5], 0.8));
        scene.sun.dir = [0.5, 0.75, -0.35];
    }
    let opts = RenderOptions { samples: 1, liquid_shadow: 0.5, ..Default::default() };
    let mut fl = Flight::new(gpu);
    let mut clock = SimClock::new(SimRate { hz: hz.max(1.0) });
    clock.max_steps = 8;
    let mut frame = |s: &mut Sys, fl: &mut Flight, steps: u32, timing: bool| -> f64 {
        r.gpu_timing = timing;
        if steps > 0 {
            let mut enc = gpu.device.create_command_encoder(&Default::default());
            s.begin_submit();
            for _ in 0..steps {
                s.encode(&mut enc);
            }
            gpu.queue.submit([enc.finish()]);
            s.after_submit(gpu);
        }
        match s {
            Sys::Gas(g) => {
                let v = VolumeSource { dims: [n; 3], origin: [0.0; 3], dx: 2.0 / n as f32, extinction: Some(g.extinction_buffer()), colour: VolumeColour::Uniform([0.92; 3]), extinction_scale: 1.0 };
                r.render_to_buffer(&scene, Some(&v), None, &opts);
            }
            Sys::Liquid(l) => {
                let dx = l.cfg.dx;
                let liq = LiquidSource {
                    field: LiquidField::Particles { buffer: l.particle_buffer(), count: l.particle_slots(), spacing: 0.5 * dx },
                    box_min: [0.0; 3],
                    box_max: l.cfg.domain(),
                    species: [LiquidSpecies::water(); 4],
                    iso: 0.4,
                    ior: 1.33,
                    cell: Some(0.5 * dx),
                    kernel: Some(2.0),
                };
                r.render_to_buffer(&scene, None, Some(&liq), &opts);
            }
        }
        fl.mark();
        r.gpu_timing = false;
        r.last_gpu_ms
    };
    let mut run = |s: &mut Sys, fl: &mut Flight, dur: f64| -> (f64, f64) {
        let base = fl.done.load(Ordering::Acquire);
        let t0 = Instant::now();
        let mut last = t0;
        let mut wait = 0.0;
        let mut frames = 0u64;
        while t0.elapsed().as_secs_f64() < dur {
            let w = Instant::now();
            fl.throttle(2);
            wait += w.elapsed().as_secs_f64();
            frames += 1;
            let now = Instant::now();
            let steps = if hz > 0.0 { clock.advance(now.duration_since(last).as_secs_f32()).0 } else if hz == 0.0 { 1 } else { 0 };
            last = now;
            frame(s, fl, steps, false);
        }
        let done = fl.done.load(Ordering::Acquire) - base;
        let el = t0.elapsed().as_secs_f64();
        gpu.sync();
        // fps, and the CPU milliseconds per frame spent outside the wait for the GPU
        (done as f64 / el, (el - wait) * 1e3 / frames.max(1) as f64)
    };
    run(s, &mut fl, 0.7);
    std::thread::sleep(Duration::from_millis(50));
    let (fps, cpu) = run(s, &mut fl, secs);
    // the render alone on this content: GPU ms from timestamps (synced, one frame per submission)
    let ms: Vec<f64> = (0..30).map(|_| frame(s, &mut fl, 0, true)).collect();
    (fps, cpu, pct(&ms, 0.5))
}

fn one(gpu: &Arc<Gpu>, r: &mut Renderer, liquid: bool, n: u32) -> Res {
    let mut s = Sys::new(gpu, liquid, n);
    let warm = if liquid { 40 } else { 60 };
    for _ in 0..warm {
        s.step();
    }
    gpu.sync();
    let mut out = Res::default();
    if let Sys::Liquid(l) = &s {
        out.particles = l.particle_slots() as f64;
    }
    // counts of one step
    for c in [&PASSES, &PIPES, &GROUPS, &DISPATCHES, &COPIES] {
        c.store(0, Ordering::Relaxed);
    }
    {
        let mut enc = gpu.device.create_command_encoder(&Default::default());
        s.begin_submit();
        s.encode(&mut Counting(&mut enc));
        gpu.queue.submit([enc.finish()]);
        s.after_submit(gpu);
    }
    out.counts = [PASSES.load(Ordering::Relaxed), PIPES.load(Ordering::Relaxed), GROUPS.load(Ordering::Relaxed), DISPATCHES.load(Ordering::Relaxed), COPIES.load(Ordering::Relaxed)].map(|v| v as f64);
    if let Sys::Gas(g) = &s {
        out.nf_dispatches = g.dispatch_counts().iter().sum::<usize>() as f64;
    }
    // GPU ms
    gpu.sync();
    let mut g = vec![];
    let mut st: Vec<Vec<f64>> = vec![vec![]; 5];
    for _ in 0..60 {
        match &mut s {
            Sys::Gas(f) => {
                let t = f.step_timed(0.02);
                g.push(t.total_ms);
                for (k, v) in [t.advect_ms, t.cells_faces_ms, t.forces_ms, t.project_ms, t.maxvel_ms + t.tiles_ms].into_iter().enumerate() {
                    st[k].push(v);
                }
            }
            Sys::Liquid(l) => g.push(l.step_timed(1.0 / 60.0)),
        }
    }
    out.gpu_ms = pct(&g, 0.5);
    match &mut s {
        Sys::Gas(_) => {
            out.stages = ["advect", "cells_faces", "forces", "projection", "maxvel"].into_iter().zip(st.iter().map(|v| pct(v, 0.5))).collect();
        }
        Sys::Liquid(l) => {
            let t = l.time_stages_gpu(1.0 / 120.0, 20);
            out.stages = vec![("p2g", t.p2g_ms), ("grid", t.grid_ms), ("viscosity", t.viscosity_ms), ("projection", t.project_ms), ("g2p", t.g2p_ms)];
        }
    }
    // pipelined recording
    let steps = if n >= 128 { 150 } else { 300 };
    let (rec, fin, sub, wall) = pipelined(gpu, &mut s, steps, 1);
    out.record_us = rec;
    out.finish_us = fin;
    out.submit_us = sub;
    out.wall_ms = wall;
    out.record4_us = pipelined(gpu, &mut s, steps / 4, 4).0;
    // the whole loop
    out.loop60 = whole_loop(gpu, &mut s, r, n, 60.0, 3.0).0;
    (out.loop_every, out.loop_every_cpu, _) = whole_loop(gpu, &mut s, r, n, 0.0, 3.0);
    (out.loop_render, out.loop_render_cpu, out.render_gpu) = whole_loop(gpu, &mut s, r, n, -1.0, 2.0);
    // the solver's own share (records nothing: the state no longer matters after this)
    gpu.sync();
    let mut v = vec![];
    for _ in 0..200 {
        let t = Instant::now();
        s.begin_submit();
        s.encode(&mut Null);
        v.push(t.elapsed().as_secs_f64() * 1e6);
    }
    out.nf_us = pct(&v, 0.5);
    gpu.sync();
    out
}

pub fn run(gpu: &Arc<Gpu>) {
    let tag = std::env::var("NF_CPU_TAG").unwrap_or_else(|_| "cpu_profile".to_string());
    let rounds: usize = std::env::var("NF_CPU_ROUNDS").ok().and_then(|v| v.parse().ok()).unwrap_or(2);
    let mut csv = Csv::new(&tag, gpu);
    csv.comment("cpu_profile: see nf_final/src/cpu.rs. counts = per step; *_us = CPU microseconds per step (median); gpu_ms = timestamps, synced; loop_fps = whole loop (render 960x540 1 spp every frame, sim at 60 Hz or every frame), at most 2 frames in flight. Cases alternate (gas 64, gas 128, liquid 64, liquid 128) for NF_CPU_ROUNDS rounds; values are means over rounds.");
    let mut r = Renderer::new(gpu);
    // NF_CPU_CASES: a comma list of g64, g128, l64, l128 (default all)
    let only = std::env::var("NF_CPU_CASES").unwrap_or_default();
    let cases: Vec<(bool, u32)> = [(false, 64u32), (false, 128), (true, 64), (true, 128)]
        .into_iter()
        .filter(|(l, n)| only.is_empty() || only.split(',').any(|c| c == format!("{}{n}", if *l { "l" } else { "g" })))
        .collect();
    let mut acc: Vec<Vec<Res>> = cases.iter().map(|_| vec![]).collect();
    let (ub, _) = quiet(gpu, "cpu");
    for _ in 0..rounds {
        for (i, (liq, n)) in cases.iter().enumerate() {
            acc[i].push(one(gpu, &mut r, *liq, *n));
        }
    }
    let ua = gpu_util(3);
    for (i, (liq, n)) in cases.iter().enumerate() {
        let scene = if *liq { "liquid" } else { "gas" };
        let v = format!("n{n}");
        let rs = &acc[i];
        let m = |f: &dyn Fn(&Res) -> f64| mean(&rs.iter().map(f).collect::<Vec<_>>());
        let row = |csv: &mut Csv, metric: &str, val: f64, unit: &str| csv.row("cpu_profile", scene, &v, metric, val, unit);
        let names = ["passes", "set_pipeline", "set_bind_group", "dispatches", "copies_clears"];
        for (k, nm) in names.iter().enumerate() {
            row(&mut csv, nm, m(&|r| r.counts[k]), "per step");
        }
        row(&mut csv, "record_us", m(&|r| r.record_us), "us per step");
        row(&mut csv, "finish_us", m(&|r| r.finish_us), "us per step");
        row(&mut csv, "submit_us", m(&|r| r.submit_us), "us per step");
        row(&mut csv, "record4_us", m(&|r| r.record4_us), "us per step");
        row(&mut csv, "nf_us", m(&|r| r.nf_us), "us per step");
        row(&mut csv, "wall_ms", m(&|r| r.wall_ms), "ms per step");
        row(&mut csv, "gpu_ms", m(&|r| r.gpu_ms), "ms per step");
        row(&mut csv, "loop60_fps", m(&|r| r.loop60), "1/s");
        row(&mut csv, "loop_every_fps", m(&|r| r.loop_every), "1/s");
        row(&mut csv, "loop_render_only_fps", m(&|r| r.loop_render), "1/s");
        row(&mut csv, "loop_every_cpu_ms", m(&|r| r.loop_every_cpu), "CPU ms per frame outside the GPU wait");
        row(&mut csv, "loop_render_only_cpu_ms", m(&|r| r.loop_render_cpu), "CPU ms per frame outside the GPU wait");
        row(&mut csv, "render_gpu_ms", m(&|r| r.render_gpu), "ms (timestamps, synced)");
        row(&mut csv, "particles", m(&|r| r.particles), "");
        for (k, (sn, _)) in rs[0].stages.iter().enumerate() {
            row(&mut csv, &format!("stage_{sn}_ms"), m(&|r| r.stages[k].1), "ms");
        }
        csv.util("cpu_profile", scene, &v, ub, ua);
        let c = |k: usize| m(&|r| r.counts[k]);
        eprintln!(
            "{scene:6} n{n:3}: passes {:.0} pipes {:.0} groups {:.0} dispatches {:.0} copies {:.0} | record {:.0} us (x4: {:.0}) finish {:.0} submit {:.0} nf {:.0} | wall {:.3} ms gpu {:.3} ms | loop60 {:.0} fps every {:.0} fps (cpu {:.2} ms) render-only {:.0} (cpu {:.2} ms, render gpu {:.3} ms) | {}",
            c(0),
            c(1),
            c(2),
            c(3),
            c(4),
            m(&|r| r.record_us),
            m(&|r| r.record4_us),
            m(&|r| r.finish_us),
            m(&|r| r.submit_us),
            m(&|r| r.nf_us),
            m(&|r| r.wall_ms),
            m(&|r| r.gpu_ms),
            m(&|r| r.loop60),
            m(&|r| r.loop_every),
            m(&|r| r.loop_every_cpu),
            m(&|r| r.loop_render),
            m(&|r| r.loop_render_cpu),
            m(&|r| r.render_gpu),
            rs[0].stages.iter().enumerate().map(|(k, (sn, _))| format!("{sn} {:.3}", m(&|r| r.stages[k].1))).collect::<Vec<_>>().join(" ")
        );
    }
    csv.save();
}
