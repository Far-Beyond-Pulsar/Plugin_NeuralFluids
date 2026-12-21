//! (6) The frame-rate model, measured by running the loop: simulation stepped at a fixed rate (30, 60, 120 Hz of wall
//! time, `SimClock`), `step_blended` on every step, the state blend and the volume render on EVERY frame, pipelined with
//! a frame latency limit of 2 frames (a swap chain stand-in: the loop never runs more than 2 frames ahead of the GPU).
//! No window and no present: the displayed rate of a real window is this rate capped by the display and the present cost.
use crate::render::cam;
use crate::*;
use nf_render::*;
use nf_solver::*;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

struct Rig {
    gpu: Arc<Gpu>,
    s: FluidSystem,
    blend: StateBlend,
    r: Renderer,
    scene: Scene,
    opts: RenderOptions,
    n: u32,
    sp: [SpeciesVolume; 4],
    done: Arc<AtomicU64>,
    submitted: u64,
}

impl Rig {
    fn new(gpu: &Arc<Gpu>, n: u32, level: QualityLevel, scale: f32) -> Rig {
        let mut s = scenes::smoke_plume(gpu, [n, n, n]);
        s.cfg.substeps = Some(1);
        let p = FluidPreset::of(level);
        s.set_projection(p.projection);
        s.set_quality(p.quality);
        for _ in 0..120 {
            s.step(0.02);
        }
        gpu.sync();
        let blend = StateBlend::new(gpu, 4 * n * n * n);
        let (w, h) = ((960.0 * scale) as u32, (540.0 * scale) as u32);
        let mut scene = Scene::new(cam(w, h, [1.0, 1.15, -3.0], [1.0, 1.0, 1.0], 0.7));
        scene.sun.dir = [0.5, 0.7, -0.4];
        scene.colliders.push(nf_render::Collider { shape: nf_render::Shape::Sphere { centre: [1.15, 1.1, 1.0], radius: 0.25 }, colour: [0.85, 0.25, 0.2], reflectivity: 0.2 });
        let sp0 = &s.cfg.species[0];
        let mut sp = [SpeciesVolume { extinction: 0.0, albedo: [1.0; 3] }; 4];
        sp[0] = SpeciesVolume { extinction: sp0.extinction, albedo: sp0.colour };
        Rig { gpu: gpu.clone(), s, blend, r: Renderer::new(gpu), scene, opts: RenderOptions { samples: 1, ..Default::default() }, n, sp, done: Arc::new(AtomicU64::new(0)), submitted: 0 }
    }

    /// Wait until at most `lag` frames are in flight.
    fn throttle(&self, lag: u64) {
        while self.submitted.saturating_sub(self.done.load(Ordering::Acquire)) > lag {
            let _ = self.gpu.device.poll(wgpu::PollType::Poll);
            std::thread::yield_now();
        }
    }

    fn mark_submitted(&mut self) {
        self.submitted += 1;
        let d = self.done.clone();
        self.gpu.queue.on_submitted_work_done(move || {
            d.fetch_add(1, Ordering::AcqRel);
        });
    }

    /// One frame: `steps` simulation steps, the blend at `alpha`, the render. No wait.
    fn frame(&mut self, steps: u32, dt: f32, alpha: f32, render: bool, blend: bool) {
        for _ in 0..steps {
            self.s.step_blended(&self.blend, dt);
        }
        if blend {
            let mut enc = self.gpu.device.create_command_encoder(&Default::default());
            self.blend.blend(&mut enc, &self.s.c, alpha);
            self.gpu.queue.submit([enc.finish()]);
        }
        if render {
            let n = self.n;
            let v = VolumeSource {
                dims: [n; 3],
                origin: [0.0; 3],
                dx: 2.0 / n as f32,
                extinction: None,
                colour: VolumeColour::Species { fractions: self.blend.output(), species: self.sp },
                extinction_scale: 1.0,
            };
            self.r.render_to_buffer(&self.scene, Some(&v), None, &self.opts);
        }
        self.mark_submitted();
    }

    /// Displayed frames per second over `secs` of wall clock; sim stepped at `hz` of wall time (0 = never).
    fn fps(&mut self, hz: f32, secs: f64, render: bool, blend: bool) -> (f64, u64) {
        let mut clock = SimClock::new(SimRate { hz: hz.max(1.0) });
        clock.max_steps = 64;
        let warm = Instant::now();
        let mut last = Instant::now();
        let mut steps_total = 0u64;
        // warm-up second (pipelines, clocks)
        while warm.elapsed() < Duration::from_millis(700) {
            self.throttle(2);
            let now = Instant::now();
            let (n, a) = if hz > 0.0 { clock.advance(now.duration_since(last).as_secs_f32()) } else { (0, 0.0) };
            last = now;
            self.frame(n, clock.dt(), a, render, blend);
        }
        self.gpu.sync();
        let base = self.done.load(Ordering::Acquire);
        let t0 = Instant::now();
        last = t0;
        while t0.elapsed().as_secs_f64() < secs {
            self.throttle(2);
            let now = Instant::now();
            let (n, a) = if hz > 0.0 { clock.advance(now.duration_since(last).as_secs_f32()) } else { (0, 0.0) };
            last = now;
            steps_total += n as u64;
            self.frame(n, clock.dt(), a, render, blend);
        }
        // frames completed inside the window (the ones in flight at the end are not counted)
        let done = self.done.load(Ordering::Acquire) - base;
        let dt = t0.elapsed().as_secs_f64();
        self.gpu.sync();
        (done as f64 / dt, steps_total)
    }
}

pub fn run(gpu: &Arc<Gpu>) {
    let mut csv = Csv::new("frame_model", gpu);
    csv.comment("frame_model: measured loop (see nf_final/src/frame.rs): per frame the volume render (1 spp, network on) of the BLENDED species field, per simulation step `step_blended`; the simulation runs at hz (SimClock on wall time), the render at the full rate the GPU allows (frame latency limit 2). fps = frames completed per second over 4 s after a 0.7 s warm-up; no window, no present. scale 0.5 = render at 480x270 (the bilinear upscale to the window is not included).\nmodel rows: parts measured separately in the same rig: render_ms (render only, pipelined), blend_ms, sim_step_ms (pipelined, Faithful or Fastest preset), predicted_fps = 1000 / (render + blend + hz * step / fps) solved for the fixed point.");
    let secs = 4.0;
    let levels = [(QualityLevel::Faithful, "faithful"), (QualityLevel::Fastest, "fastest")];
    for n in [128u32, 64] {
        for (level, lname) in levels {
            let (ub, _) = quiet(gpu, &format!("frame n{n} {lname}"));
            for scale in [1.0f32, 0.5] {
                let mut rig = Rig::new(gpu, n, level, scale);
                // parts, pipelined. The render reads the blend's output: fill it with the current state first (an empty
                // field renders about 5x faster than the plume and makes the predicted fps far too high)
                {
                    let mut enc = gpu.device.create_command_encoder(&Default::default());
                    rig.blend.blend(&mut enc, &rig.s.c, 1.0);
                    gpu.queue.submit([enc.finish()]);
                }
                let (f_render, _) = rig.fps(0.0, 1.5, true, false);
                let (f_both, _) = rig.fps(0.0, 1.5, true, true);
                gpu.sync();
                let t0 = Instant::now();
                for _ in 0..200 {
                    let dt = 0.02;
                    rig.s.step_blended(&rig.blend, dt);
                }
                gpu.sync();
                let sim_ms = t0.elapsed().as_secs_f64() * 1e3 / 200.0;
                let render_ms = 1000.0 / f_render;
                let blend_ms = (1000.0 / f_both - render_ms).max(0.0);
                let scene = format!("n{n}_{lname}");
                for hz in [30.0f32, 60.0, 120.0] {
                    let mut rounds = vec![];
                    let mut steps = vec![];
                    for _ in 0..2 {
                        // A,B,A,B over the rates would need a rig per rate; two rounds of this rate are averaged
                        let (f, st) = rig.fps(hz, secs, true, true);
                        rounds.push(f);
                        steps.push(st as f64 / secs);
                    }
                    let f = mean(&rounds);
                    // fixed point: frame_ms = render + blend + hz * sim_ms * frame_ms / 1000
                    let pred = 1000.0 / ((render_ms + blend_ms) / (1.0 - hz as f64 * sim_ms / 1000.0).max(0.05));
                    let var = format!("hz{hz:.0}_scale{scale}");
                    csv.row("frame_model", &scene, &var, "grid_n", n as f64, "cells");
                    csv.row("frame_model", &scene, &var, "sim_hz", hz as f64, "Hz");
                    csv.row("frame_model", &scene, &var, "render_scale", scale as f64, "");
                    csv.row("frame_model", &scene, &var, "fps", f, "1/s");
                    csv.row("frame_model", &scene, &var, "fps_round_min", rounds.iter().cloned().fold(f64::INFINITY, f64::min), "1/s");
                    csv.row("frame_model", &scene, &var, "fps_round_max", rounds.iter().cloned().fold(0.0, f64::max), "1/s");
                    csv.row("frame_model", &scene, &var, "ms_median", 1000.0 / f, "ms");
                    csv.row("frame_model", &scene, &var, "fraction_of_1000fps", f / 1000.0, "");
                    csv.row("frame_model", &scene, &var, "sim_steps_per_second", mean(&steps), "1/s");
                    csv.row("frame_model", &scene, &var, "render_ms", render_ms, "ms");
                    csv.row("frame_model", &scene, &var, "blend_ms", blend_ms, "ms");
                    csv.row("frame_model", &scene, &var, "sim_step_ms", sim_ms, "ms");
                    csv.row("frame_model", &scene, &var, "predicted_fps", pred, "1/s");
                    csv.util("frame_model", &scene, &var, ub, gpu_util(2));
                    eprintln!("n{n:3} {lname:8} scale {scale} sim {hz:3.0} Hz: {f:7.1} fps ({:.1} % of 1000)  [render {render_ms:.3} blend {blend_ms:.3} step {sim_ms:.3} ms, steps/s {:.0}, predicted {pred:.0}]", f / 10.0, mean(&steps));
                }
                csv.save();
            }
        }
    }
}
