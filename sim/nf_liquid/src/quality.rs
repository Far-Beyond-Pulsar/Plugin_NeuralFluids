//! Liquid performance / quality settings. `LiquidQuality::Faithful` is `LiquidConfig::new`'s default; every other
//! level trades exactness for speed (or the reverse for `Max`), see `nf_solver/SETTINGS.md` for the measured effect.
use crate::config::*;
#[cfg(feature = "standalone")]
use crate::kernels::*;
#[cfg(feature = "standalone")]
use nf_core::{Encoder, Gpu};
use nf_solver::ProjectionKind;
#[cfg(feature = "standalone")]
use std::sync::Arc;
#[cfg(feature = "standalone")]
use wgpu::Buffer;

/// Named liquid levels.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum LiquidQuality {
    Fastest,
    Fast,
    Balanced,
    Faithful,
    Max,
}
impl LiquidQuality {
    pub const ALL: [LiquidQuality; 5] = [
        LiquidQuality::Fastest,
        LiquidQuality::Fast,
        LiquidQuality::Balanced,
        LiquidQuality::Faithful,
        LiquidQuality::Max,
    ];
    pub fn name(self) -> &'static str {
        match self {
            LiquidQuality::Fastest => "fastest",
            LiquidQuality::Fast => "fast",
            LiquidQuality::Balanced => "balanced",
            LiquidQuality::Faithful => "faithful",
            LiquidQuality::Max => "max",
        }
    }
}

/// The settings a level sets on a `LiquidConfig`.
///
/// * `particles_per_cell` (4 / 8 / 16): fewer particles = proportionally cheaper P2G / G2P and a noisier,
///   sparser free surface (4: visible holes in thin sheets); 16 doubles the cost for a smoother surface.
/// * `flip_ratio`: 1 = pure FLIP (lively, noisy), 0 = pure PIC (damped, smooth). Lower ratios cost nothing
///   but lose splash energy (0.9 loses the fine detail of a breaking wave).
/// * `substeps`: sub-steps per `step(dt)`; one sub-step halves the cost and doubles the CFL number
///   (particles may then cross 2+ cells per sub-step at 4 m/s, dt 1/60, dx 2.5 cm).
/// * `projection`: cycles of the pressure solve; fewer cycles leave more divergence (volume drift).
/// * `viscosity_iters`: Jacobi iterations of the implicit viscosity (only for viscous species).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LiquidPreset {
    pub level: LiquidQuality,
    pub particles_per_cell: u32,
    pub flip_ratio: f32,
    pub substeps: Substeps,
    pub projection: ProjectionKind,
    pub viscosity_iters: u32,
}

impl LiquidPreset {
    pub fn of(level: LiquidQuality) -> LiquidPreset {
        let mg = |v| ProjectionKind::Multigrid {
            vcycles: v,
            pre: 2,
            post: 2,
        };
        let (ppc, flip, sub, proj, visc) = match level {
            LiquidQuality::Fastest => (4, 0.90, Substeps::Fixed(1), mg(1), 8),
            LiquidQuality::Fast => (4, 0.95, Substeps::Fixed(1), mg(2), 12),
            LiquidQuality::Balanced => (8, 0.97, Substeps::Fixed(1), mg(2), 20),
            LiquidQuality::Faithful => (8, 0.97, Substeps::Fixed(2), mg(2), 20),
            LiquidQuality::Max => (16, 0.98, Substeps::Adaptive { cfl: 1.0, max: 4 }, mg(3), 40),
        };
        LiquidPreset {
            level,
            particles_per_cell: ppc,
            flip_ratio: flip,
            substeps: sub,
            projection: proj,
            viscosity_iters: visc,
        }
    }
}

impl LiquidConfig {
    /// Apply a level. The particle capacity is scaled with `particles_per_cell` (relative to the 8 of the default)
    /// so a pool seeded at the level's density fits.
    pub fn with_quality(mut self, level: LiquidQuality) -> Self {
        let p = LiquidPreset::of(level);
        let scale = p.particles_per_cell as f64 / self.particles_per_cell.max(1) as f64;
        self.capacity = ((self.capacity as f64 * scale) as u64).min(u32::MAX as u64) as u32;
        self.particles_per_cell = p.particles_per_cell;
        self.flip_ratio = p.flip_ratio;
        self.substeps = p.substeps;
        self.projection = p.projection;
        self.viscosity_iters = p.viscosity_iters;
        self
    }
}

/// How `ParticleBlend::blend` fills in the states between two simulation steps.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum BlendMode {
    /// position between the previous and the current state: exact for linear motion, lags the physics by up to
    /// one simulation interval
    Lerp,
    /// current position + velocity * alpha * step: no lag, but overshoots where the velocity changes during the
    /// step (collisions, splashes)
    Extrapolate,
}

/// Render-rate interpolation of the particle positions (`SimRate`): capture before the step, blend after.
#[cfg(feature = "standalone")]
pub struct ParticleBlend {
    gpu: Arc<Gpu>,
    ctx: Ctx,
    prev: Buffer,
    out: Buffer,
    slots: u32,
    /// a particle that moved farther than this between two states (a recycled slot) is not blended (metres)
    pub max_jump: f32,
}
#[cfg(feature = "standalone")]
impl ParticleBlend {
    pub fn new(gpu: &Arc<Gpu>, slots: u32) -> Self {
        Self::with_pipes(gpu, &Pipes::new(gpu), slots)
    }
    pub fn with_pipes(gpu: &Arc<Gpu>, pipes: &Arc<Pipes>, slots: u32) -> Self {
        ParticleBlend {
            gpu: gpu.clone(),
            ctx: Ctx::new(gpu, pipes),
            prev: gpu.storage("pblend prev", slots as u64 * 16),
            out: gpu.storage("pblend out", slots as u64 * 16),
            slots,
            max_jump: 0.5,
        }
    }
    /// Copy the current positions as the "previous" state (call before `LiquidSystem::step`).
    pub fn capture<E: Encoder + ?Sized>(&self, enc: &mut E, pos: &Buffer) {
        enc.copy_buffer(pos, 0, &self.prev, 0, self.slots as u64 * 16);
    }
    pub fn capture_now(&self, pos: &Buffer) {
        let mut enc = self.gpu.device.create_command_encoder(&Default::default());
        self.capture(&mut enc, pos);
        self.gpu.queue.submit([enc.finish()]);
    }
    /// Positions at `alpha` (0 = previous state, 1 = current) into the returned buffer (vec4: xyz, species).
    pub fn blend<E: Encoder + ?Sized>(
        &mut self,
        enc: &mut E,
        pos: &Buffer,
        vel: &Buffer,
        alpha: f32,
        sim_dt: f32,
        mode: BlendMode,
    ) -> &Buffer {
        self.ctx.reset();
        {
            let mut rec = Rec::new(&mut self.ctx, enc);
            let p = Params {
                d: [self.slots, 0, 0, 0],
                a: [(mode == BlendMode::Extrapolate) as u32, 0, 0, 0],
                f: [alpha, sim_dt, self.max_jump, 0.0],
                ..Default::default()
            };
            rec.dispatch(
                "pblend",
                &[&self.prev, pos, vel, &self.out],
                p,
                [self.slots.div_ceil(256), 1, 1],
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
