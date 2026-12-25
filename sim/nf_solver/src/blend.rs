//! Simulation rate decoupled from the render rate.
//!
//! `SimClock` turns render frame times into a number of fixed simulation steps plus the fraction `alpha` of
//! the next interval the render is at; `StateBlend` keeps the state before the last step and produces
//! `prev + alpha (cur - prev)` on the GPU, so the renderer can draw at a rate higher than the simulation rate.
//! Opt-in: see `SimRate` (accuracy: the blend is a cross-fade of two states, it lags the physics by up to one
//! simulation interval and ghosts fast thin features).
use crate::kernels::*;
use crate::quality::SimRate;
use nf_core::{Encoder, Gpu};
use std::sync::Arc;
use wgpu::Buffer;

/// Fixed-rate accumulator.
#[derive(Clone, Debug)]
pub struct SimClock {
    pub rate: SimRate,
    acc: f32,
    /// at most this many steps per `advance` (a long hitch must not trigger a spiral of death)
    pub max_steps: u32,
}

impl SimClock {
    pub fn new(rate: SimRate) -> Self {
        SimClock {
            rate,
            acc: 0.0,
            max_steps: 8,
        }
    }
    /// Seconds per simulation step.
    pub fn dt(&self) -> f32 {
        1.0 / self.rate.hz
    }
    /// Advance by one render frame of `render_dt` seconds. Returns the number of simulation steps to run
    /// (each of `dt()` seconds) and `alpha` in [0, 1): the render time between the state before the last
    /// step (0) and the state after it (1)... after running the returned steps, blend with `alpha`.
    pub fn advance(&mut self, render_dt: f32) -> (u32, f32) {
        self.acc += render_dt;
        let dt = self.dt();
        let mut n = (self.acc / dt).floor() as u32;
        if n > self.max_steps {
            n = self.max_steps;
            self.acc = 0.0; // drop the backlog
        } else {
            self.acc -= n as f32 * dt;
        }
        (n, (self.acc / dt).clamp(0.0, 1.0))
    }
}

/// Two-state blend of a GPU buffer of `f32` (a species field, extinction, ...).
pub struct StateBlend {
    ctx: Ctx,
    prev: Buffer,
    out: Buffer,
    floats: u32,
}

impl StateBlend {
    #[cfg(feature = "standalone")]
    pub fn new(gpu: &Arc<Gpu>, floats: u32) -> Self {
        Self::with_pipes(gpu, &Pipes::shared(gpu), floats)
    }
    pub fn with_pipes(gpu: &Arc<Gpu>, pipes: &Arc<Pipes>, floats: u32) -> Self {
        StateBlend {
            ctx: Ctx::new(gpu, pipes),
            prev: gpu.storage("blend prev", floats as u64 * 4),
            out: gpu.storage("blend out", floats as u64 * 4),
            floats,
        }
    }
    /// Record the state before a simulation step (call before the step is submitted).
    pub fn capture<E: Encoder + ?Sized>(&self, enc: &mut E, src: &Buffer) {
        enc.copy_buffer(src, 0, &self.prev, 0, self.floats as u64 * 4);
    }
    /// Capture right now (submits a copy).
    #[cfg(feature = "standalone")]
    pub fn capture_now(&self, src: &Buffer) {
        let gpu = self.ctx.gpu.clone();
        let mut enc = gpu.device.create_command_encoder(&Default::default());
        self.capture(&mut enc, src);
        gpu.queue.submit([enc.finish()]);
    }
    /// `out = prev + alpha (cur - prev)`; returns the output buffer. One call per submit.
    pub fn blend<E: Encoder + ?Sized>(&mut self, enc: &mut E, cur: &Buffer, alpha: f32) -> &Buffer {
        self.ctx.reset();
        {
            let mut rec = Rec::new(&mut self.ctx, enc);
            rec.dispatch(
                "lerp_f",
                &[&self.prev, cur, &self.out],
                Params {
                    d: [self.floats, 0, 0, 0],
                    f: [alpha, 0.0, 0.0, 0.0],
                    ..Default::default()
                },
                groups1(self.floats),
            );
        }
        self.ctx.flush();
        &self.out
    }
    pub fn previous(&self) -> &Buffer {
        &self.prev
    }
    pub fn output(&self) -> &Buffer {
        &self.out
    }
}

#[cfg(feature = "standalone")]
impl crate::fluid::FluidSystem {
    /// One step that also records the species before it into `blend` (so the render can draw states between).
    pub fn step_blended(&mut self, blend: &StateBlend, dt: f32) {
        blend.capture_now(&self.c);
        self.step(dt);
    }
}
