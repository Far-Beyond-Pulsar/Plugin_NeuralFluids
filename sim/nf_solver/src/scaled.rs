//! Resolution scaling: simulate on a grid `scale` times coarser per axis and resample the result to the render
//! grid. Opt-in (`QualitySettings::sim_scale`). The resampling is a hook: implement `Upsampler` (a learned
//! upscaler, for example) and pass it to `ScaledFluid::with_upsampler`; the default is trilinear.
//!
//! Cost in accuracy: the physics runs at the coarse resolution, so features smaller than `scale` render cells
//! (thin filaments, small vortices, sharp edges) are not simulated; trilinear resampling softens the edges
//! by a further ~`scale / 2` render cells. The cost of a step falls roughly with `scale^3`.
use crate::fluid::*;
use crate::kernels::*;
use nf_core::Gpu;
use std::sync::Arc;
use wgpu::{Buffer, CommandEncoder};

/// Resamples a cell-centred field from the simulation grid to the render grid.
pub trait Upsampler {
    /// Record the resampling of `src` (`channels` f32 per cell, `src_dims`) into `dst` (`dst_dims`).
    /// `channels` is 4 for the species buffer and 1 for the extinction buffer.
    fn upsample(
        &mut self,
        enc: &mut CommandEncoder,
        src: &Buffer,
        src_dims: [u32; 3],
        dst: &Buffer,
        dst_dims: [u32; 3],
        channels: u32,
    );
}

/// Default: cell-centred trilinear interpolation (exact for linear fields, bounded by the source min / max).
pub struct TrilinearUpsampler {
    ctx: Ctx,
}
impl TrilinearUpsampler {
    pub fn new(gpu: &Arc<Gpu>) -> Self {
        TrilinearUpsampler {
            ctx: Ctx::new(gpu, &Pipes::shared(gpu)),
        }
    }
}
impl Upsampler for TrilinearUpsampler {
    fn upsample(
        &mut self,
        enc: &mut CommandEncoder,
        src: &Buffer,
        src_dims: [u32; 3],
        dst: &Buffer,
        dst_dims: [u32; 3],
        channels: u32,
    ) {
        self.ctx.reset();
        {
            let mut rec = Rec::new(&mut self.ctx, enc);
            let mut p = Params {
                d: [dst_dims[0], dst_dims[1], dst_dims[2], 0],
                a: [src_dims[0], src_dims[1], src_dims[2], 0],
                ..Default::default()
            };
            p.a[3] = channels;
            rec.dispatch(
                if channels == 4 {
                    "upsample_v4"
                } else {
                    "upsample_f1"
                },
                &[src, dst],
                p,
                groups3(dst_dims),
            );
        }
        self.ctx.flush();
    }
}

/// A fluid simulated at `1/scale` resolution with render-resolution outputs.
pub struct ScaledFluid {
    pub sim: FluidSystem,
    pub render_dims: [u32; 3],
    pub scale: u32,
    /// species fractions at render resolution (vec4 per cell)
    pub species: Buffer,
    /// per cell `sum_k c_k extinction_k` at render resolution
    pub extinction: Buffer,
    up: Box<dyn Upsampler>,
    gpu: Arc<Gpu>,
}

impl ScaledFluid {
    /// `render_cfg` describes the fluid at render resolution; the simulation uses `dims / scale`, `dx * scale`
    /// (colliders, emitters and boundaries are in metres and unchanged). `scale` defaults to
    /// `render_cfg.quality.sim_scale`.
    pub fn new(gpu: &Arc<Gpu>, render_cfg: FluidConfig) -> Self {
        let up = Box::new(TrilinearUpsampler::new(gpu));
        Self::with_upsampler(gpu, render_cfg, up)
    }
    pub fn with_upsampler(gpu: &Arc<Gpu>, render_cfg: FluidConfig, up: Box<dyn Upsampler>) -> Self {
        let scale = render_cfg.quality.sim_scale.max(1);
        let rd = render_cfg.dims;
        assert!(
            rd.iter().all(|d| d % scale == 0),
            "render dims {:?} must be divisible by sim_scale {scale}",
            rd
        );
        let mut cfg = render_cfg.clone();
        cfg.dims = [rd[0] / scale, rd[1] / scale, rd[2] / scale];
        cfg.dx = render_cfg.dx * scale as f32;
        let n = (rd[0] * rd[1] * rd[2]) as u64;
        ScaledFluid {
            sim: FluidSystem::new(gpu, cfg),
            render_dims: rd,
            scale,
            species: gpu.storage("render species", 4 * n * 4),
            extinction: gpu.storage("render extinction", n * 4),
            up,
            gpu: gpu.clone(),
        }
    }
    /// Step the simulation and resample the species and the extinction to the render grid.
    pub fn step(&mut self, dt: f32) {
        self.sim.step(dt);
        self.resample();
    }
    /// Resample the current simulation state (one submit).
    pub fn resample(&mut self) {
        let sd = self.sim.cfg.dims;
        let mut enc = self.gpu.device.create_command_encoder(&Default::default());
        self.up.upsample(
            &mut enc,
            &self.sim.c,
            sd,
            &self.species,
            self.render_dims,
            4,
        );
        self.up.upsample(
            &mut enc,
            &self.sim.ext,
            sd,
            &self.extinction,
            self.render_dims,
            1,
        );
        self.gpu.queue.submit([enc.finish()]);
    }
    pub fn read_species(&self) -> Vec<[f32; 4]> {
        let n = (self.render_dims[0] * self.render_dims[1] * self.render_dims[2]) as usize;
        self.gpu.read(&self.species, n)
    }
}
