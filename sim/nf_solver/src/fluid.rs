//! `FluidSystem`: species, advection, forces, colliders and the projection behind one step.
//!
//! Step order: [CFL sub-steps: species advection, velocity advection] -> `cell_update` (colliders -> labels,
//! emitters, dissipation, density / viscosity / extinction) -> `faces` (beta, wall velocities, buoyancy,
//! emitter velocity) -> vorticity confinement -> viscosity -> projection (its gradient kernel also reduces the max
//! velocity for the CFL count).
//!
//! Gravity: the projection works on the pressure deviation from the ambient hydrostatic pressure, so the
//! body acceleration on a face is `g (1 - beta)` with `beta = rho_ambient / rho_face`: a uniform ambient gas
//! feels no force, open lateral boundaries stay quiet, heavy / light mixtures get buoyancy.
//!
//! Recording: [`FluidSystem::encode_step`] records one step into any [`nf_core::Encoder`] (a host's frame
//! stream or a `wgpu::CommandEncoder`) and never waits on the GPU; [`FluidSystem::step`] is the standalone
//! wrapper (one encoder, one submit). Several steps may share one submission: call
//! [`FluidSystem::begin_submit`] once per submission, then `encode_step` per step.
//!
//! CFL: with `FluidConfig::substeps = None` the number of sub-steps follows the max |velocity| of the end of a
//! previous step (a GPU reduction). `step` (standalone) reads it back at the start of the next step: that
//! readback waits for the previous step, it is exact and deterministic. `encode_step` reads it without waiting
//! (`nf_core::AsyncWord`): the estimate is one or more steps old, so it adds the largest velocity the body force
//! can add in one step (`|g| max(1, rho_ambient / rho_min - 1) dt`) before choosing the count. `substeps =
//! Some(n)` uses no reduction at all.
use crate::colliders::*;
use crate::domain::*;
use crate::kernels::*;
use crate::mac::*;
use crate::projection::*;
use crate::quality::*;
use nf_core::{AsyncWord, ComputeRecorder, Encoder, Gpu};
use std::sync::Arc;
use wgpu::Buffer;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum AdvectionScheme {
    SemiLagrangian,
    /// MacCormack with a min/max limiter over the 8 source corners
    MacCormack,
    /// BFECC (back and forth error compensation and correction): the field is compensated before the final
    /// semi-Lagrangian pass, which is clamped to the min/max of the source corners. 3 passes instead of 2.
    Bfecc,
}

#[derive(Clone, Debug)]
pub struct FluidConfig {
    pub dims: [u32; 3],
    pub dx: f32,
    pub species: Vec<Species>,
    pub ambient_density: f32,
    /// kinematic viscosity of the ambient gas
    pub ambient_viscosity: f32,
    pub gravity: [f32; 3],
    pub boundaries: Boundaries,
    pub colliders: Vec<Collider>,
    pub emitters: Vec<Emitter>,
    /// default semi-Lagrangian: MacCormack on the velocity showed grid-scale stripes and a spurious sheet along
    /// colliders in the plume scene (see NOTES); species default to MacCormack
    pub velocity_scheme: AdvectionScheme,
    pub species_scheme: AdvectionScheme,
    /// vorticity confinement strength (0 = off)
    pub vorticity: f32,
    /// implicit Jacobi diffusion iterations (0 = off)
    pub viscosity_iters: u32,
    pub projection: ProjectionKind,
    /// cells per sub-step the fastest face may travel
    pub cfl: f32,
    /// fixed sub-step count (no readback), `None` = computed from the max velocity
    pub substeps: Option<u32>,
    pub max_substeps: u32,
    /// clamp of |u| after projection (0 = off)
    pub max_velocity: f32,
    /// rescale each species after every advection sub-step so its total is unchanged (only used when every
    /// domain side is closed: semi-Lagrangian and MacCormack advection are not conservative)
    pub conserve_mass: bool,
    /// colliders the system's table holds (rounded up to a multiple of 32; more are dropped, in order)
    pub max_colliders: u32,
    /// opt-in performance / quality settings (default = the physically faithful solver, see `quality.rs`)
    pub quality: QualitySettings,
}

impl FluidConfig {
    pub fn new(dims: [u32; 3], dx: f32) -> Self {
        FluidConfig {
            dims,
            dx,
            species: vec![],
            ambient_density: 1.0,
            ambient_viscosity: 0.0,
            gravity: [0.0, -9.81, 0.0],
            boundaries: Boundaries::closed(),
            colliders: vec![],
            emitters: vec![],
            velocity_scheme: AdvectionScheme::SemiLagrangian,
            species_scheme: AdvectionScheme::MacCormack,
            vorticity: 0.0,
            viscosity_iters: 0,
            projection: ProjectionKind::Multigrid {
                vcycles: 2,
                pre: 2,
                post: 2,
            },
            cfl: 1.0,
            substeps: None,
            max_substeps: 8,
            max_velocity: 0.0,
            conserve_mass: true,
            max_colliders: DEFAULT_MAX_COLLIDERS,
            quality: QualitySettings::default(),
        }
    }

    /// The largest acceleration the body force gives a face (`|g| max(1, |1 - beta_max|)`, `beta = rho_ambient
    /// / rho`): how much faster the flow can get in one step than an estimate from before it.
    pub fn max_body_acceleration(&self) -> f32 {
        let g = (self.gravity[0] * self.gravity[0]
            + self.gravity[1] * self.gravity[1]
            + self.gravity[2] * self.gravity[2])
            .sqrt();
        let lightest = self
            .species
            .iter()
            .map(|s| s.density)
            .fold(self.ambient_density, f32::min)
            .max(1e-6);
        let heaviest = self
            .species
            .iter()
            .map(|s| s.density)
            .fold(self.ambient_density, f32::max);
        let beta_hi = self.ambient_density / lightest;
        let beta_lo = self.ambient_density / heaviest.max(1e-6);
        g * 1f32.max((beta_hi - 1.0).abs()).max((1.0 - beta_lo).abs())
    }
}

/// Emitters a system holds (the size of their GPU table).
pub const MAX_EMIT: usize = 16;

pub struct FluidSystem {
    pub cfg: FluidConfig,
    pub gpu: Arc<Gpu>,
    pub g: MacBuffers,
    pub proj: Projection,
    ctx: Ctx,
    u2: Buffer,
    v2: Buffer,
    w2: Buffer,
    u3: Buffer,
    v3: Buffer,
    w3: Buffer,
    /// species volume fractions, vec4 per cell (up to 4 species)
    pub c: Buffer,
    c2: Buffer,
    c3: Buffer,
    pub rho: Buffer,
    pub nu: Buffer,
    /// per cell `sum_k c_k extinction_k` for the renderer
    pub ext: Buffer,
    om: Buffer,
    /// the colliders and their tile mask
    colliders: ColliderTable,
    emits: Buffer,
    sp: Buffer,
    fpartial: Buffer,
    msum: Buffer,
    pub time: f32,
    pub steps: u64,
    pub last_substeps: u32,
    pub last_umax: f32,
    cull: Option<CullState>,
    half: Option<HalfBufs>,
    /// dispatches of the last step by stage: advection, cells + faces, forces, max velocity (tiles count with
    /// the advection)
    counts: [usize; 4],
    /// the non-blocking max-velocity read of `encode_step`
    cfl_read: Option<AsyncWord>,
    #[cfg(feature = "standalone")]
    timer: Option<nf_core::GpuTimer>,
    /// which part of the advection stage runs: 0 both (always, outside `step_timed_fine`), 1 species only, 2 velocity only
    advect_part: u8,
}

/// Tile bookkeeping of the active-region culling (8x8x8 tiles).
struct CullState {
    /// raw per-tile flags of this step and of the previous step
    raw: [Buffer; 2],
    flip: usize,
    act: Buffer,
    list: Buffer,
    count: Buffer,
    args: Buffer,
    td: [u32; 3],
    nt: u32,
}

/// Packed-f16 copies read by the advection kernels.
struct HalfBufs {
    u: Buffer,
    v: Buffer,
    w: Buffer,
    c: Buffer,
}

/// GPU time (ms, timestamp queries) of one step by stage.
#[derive(Clone, Debug, Default)]
pub struct GpuStepTimes {
    pub tiles_ms: f64,
    pub advect_ms: f64,
    pub cells_faces_ms: f64,
    pub forces_ms: f64,
    /// the projection, with the max-velocity reduction (done by its gradient kernel)
    pub project_ms: f64,
    /// the separate max-velocity reduction: only a step whose projection did not run (lagged) has one
    pub maxvel_ms: f64,
    pub total_ms: f64,
}

/// GPU time (ms, timestamp queries) of one real step by finer stage (`step_timed_fine`).
#[derive(Clone, Debug, Default)]
pub struct FineStepTimes {
    pub advect_species_ms: f64,
    pub advect_velocity_ms: f64,
    pub cells_faces_ms: f64,
    pub forces_ms: f64,
    pub divergence_ms: f64,
    /// the pressure solve proper (for `Neural` the network pass plus the polish sweeps)
    pub solve_ms: f64,
    pub gradient_ms: f64,
    /// tile marking (culling); the max-velocity reduction is part of `gradient_ms`
    pub misc_ms: f64,
    pub total_ms: f64,
}

#[derive(Clone, Debug, Default)]
pub struct StageTimes {
    pub advect_ms: f64,
    pub cells_faces_ms: f64,
    pub forces_ms: f64,
    /// the projection, with the max-velocity reduction (its gradient kernel)
    pub project_ms: f64,
    pub total_ms: f64,
}

fn pd(d: [u32; 3]) -> Params {
    Params {
        d: [d[0], d[1], d[2], 0],
        ..Default::default()
    }
}

/// A recording hook between stages (GPU timestamps in the standalone timing functions).
type Mark<'m, E> = &'m mut dyn FnMut(&mut E);

impl FluidSystem {
    #[cfg(feature = "standalone")]
    pub fn new(gpu: &Arc<Gpu>, cfg: FluidConfig) -> FluidSystem {
        let pipes = Pipes::shared(gpu);
        Self::with_pipes(gpu, &pipes, cfg)
    }
    pub fn with_pipes(gpu: &Arc<Gpu>, pipes: &Arc<Pipes>, cfg: FluidConfig) -> FluidSystem {
        assert!(cfg.species.len() <= 4, "at most 4 species");
        assert!(cfg.emitters.len() <= MAX_EMIT);
        let dims = cfg.dims;
        let mut g = MacBuffers::new(gpu, dims);
        g.singular = !cfg.boundaries.any_open();
        let n = (dims[0] * dims[1] * dims[2]) as u64;
        let fc = face_counts(dims);
        let s = |l: &str, c: u64| gpu.storage(l, c * 4);
        let mut proj = Projection::with_pipes(gpu, pipes, dims, cfg.projection);
        proj.max_velocity = cfg.max_velocity;
        let sys = FluidSystem {
            gpu: gpu.clone(),
            proj,
            ctx: Ctx::new(gpu, pipes),
            u2: s("u2", fc[0] as u64),
            v2: s("v2", fc[1] as u64),
            w2: s("w2", fc[2] as u64),
            u3: s("u3", fc[0] as u64),
            v3: s("v3", fc[1] as u64),
            w3: s("w3", fc[2] as u64),
            c: s("species", 4 * n),
            c2: s("species2", 4 * n),
            c3: s("species3", 4 * n),
            rho: s("rho", n),
            nu: s("nu", n),
            ext: s("ext", n),
            om: s("om", 4 * n),
            colliders: ColliderTable::new(gpu, pipes, dims, cfg.dx, cfg.max_colliders),
            emits: s("emitters", (MAX_EMIT * 16) as u64),
            sp: s("species params", 16),
            fpartial: s("species partials", 4 * (n / 256 + 64)),
            msum: s("species sums", 8),
            g,
            cfg,
            time: 0.0,
            steps: 0,
            last_substeps: 1,
            last_umax: 0.0,
            cull: None,
            half: None,
            counts: [0; 4],
            cfl_read: None,
            #[cfg(feature = "standalone")]
            timer: None,
            advect_part: 0,
        };
        sys.upload_species_params();
        sys.upload_emitters();
        let mut sys = sys;
        let colliders = sys.cfg.colliders.clone();
        sys.colliders.upload(&colliders);
        sys.apply_quality();
        sys
    }

    fn upload_species_params(&self) {
        let mut sp = [
            [self.cfg.ambient_density; 4],
            [self.cfg.ambient_viscosity; 4],
            [0.0; 4],
            [0.0; 4],
        ];
        for (k, spc) in self.cfg.species.iter().enumerate() {
            sp[0][k] = spc.density;
            sp[1][k] = spc.viscosity;
            sp[2][k] = spc.extinction;
            sp[3][k] = spc.dissipation;
        }
        self.gpu
            .queue
            .write_buffer(&self.sp, 0, bytemuck::cast_slice(&sp));
    }

    fn upload_emitters(&self) {
        let mut eb = [[[0.0f32; 4]; 4]; MAX_EMIT];
        for (i, e) in self.cfg.emitters.iter().enumerate() {
            eb[i] = e.pack();
        }
        self.gpu
            .queue
            .write_buffer(&self.emits, 0, bytemuck::cast_slice(&eb));
    }

    // ---------------------------------------------------------------- scene changes

    /// Replace the colliders (at most `cfg.max_colliders`; more are dropped, in order). Applies from the next
    /// recorded step: the colliders are rasterised every step. Kinematic colliders move by `velocity * dt` each
    /// step, on the GPU, so each step of a submission sees its own pose. A host that writes the colliders on the
    /// GPU uses [`FluidSystem::colliders`] instead.
    pub fn set_colliders(&mut self, colliders: &[Collider]) {
        self.cfg.colliders.clear();
        self.cfg.colliders.extend_from_slice(
            &colliders[..colliders.len().min(self.colliders.capacity() as usize)],
        );
        self.colliders.upload(&self.cfg.colliders);
    }
    /// The collider table: a host that writes the records on the GPU (the frame's colliders, mapped into this
    /// grid) records into [`ColliderTable::buffer`] and calls [`ColliderTable::written_on_gpu`].
    pub fn colliders(&mut self) -> &mut ColliderTable {
        &mut self.colliders
    }
    /// The collider table (read access: its buffer, capacity).
    pub fn collider_table(&self) -> &ColliderTable {
        &self.colliders
    }
    /// Replace the emitters (at most [`MAX_EMIT`]).
    pub fn set_emitters(&mut self, emitters: &[Emitter]) {
        self.cfg.emitters.clear();
        self.cfg
            .emitters
            .extend_from_slice(&emitters[..emitters.len().min(MAX_EMIT)]);
        self.upload_emitters();
    }
    /// Change the gravity (metres per second squared, in the grid's axes).
    pub fn set_gravity(&mut self, g: [f32; 3]) {
        self.cfg.gravity = g;
    }

    // ---------------------------------------------------------------- state access
    pub fn n_cells(&self) -> usize {
        self.g.n_cells()
    }
    pub fn set_projection(&mut self, k: ProjectionKind) {
        self.cfg.projection = k;
        self.proj.set_kind(k);
    }
    /// Upload the species fractions (x,y,z,w = species 0..3 per cell).
    pub fn upload_species(&self, c: &[[f32; 4]]) {
        assert_eq!(c.len(), self.n_cells());
        self.gpu.upload(&self.c, c);
    }
    /// GPU buffer of the per-cell extinction (`sum_k c_k * extinction_k`), valid after a step.
    pub fn extinction_buffer(&self) -> &Buffer {
        &self.ext
    }
    /// GPU buffer of the species fractions (vec4 per cell).
    pub fn species_buffer(&self) -> &Buffer {
        &self.c
    }
    /// Bytes of the parameter arena pages the system's recording holds (grows to one submission's need once).
    pub fn arena_bytes(&self) -> u64 {
        self.ctx.arena_bytes()
    }
    /// Set the velocity field from a function of the face position (metres); faces get the matching component.
    pub fn set_velocity(&self, f: impl Fn([f32; 3]) -> [f32; 3]) {
        let d = self.cfg.dims;
        let dx = self.cfg.dx;
        let mut out: [Vec<f32>; 3] = [vec![], vec![], vec![]];
        for a in 0..3 {
            let mut m = d;
            m[a] += 1;
            let mut v = Vec::with_capacity((m[0] * m[1] * m[2]) as usize);
            for z in 0..m[2] {
                for y in 0..m[1] {
                    for x in 0..m[0] {
                        let mut p = [
                            (x as f32 + 0.5) * dx,
                            (y as f32 + 0.5) * dx,
                            (z as f32 + 0.5) * dx,
                        ];
                        p[a] -= 0.5 * dx;
                        v.push(f(p)[a]);
                    }
                }
            }
            out[a] = v;
        }
        self.gpu.upload(&self.g.u, &out[0]);
        self.gpu.upload(&self.g.v, &out[1]);
        self.gpu.upload(&self.g.w, &out[2]);
    }

    // ---------------------------------------------------------------- stages
    /// Dispatch a kernel with variant flags; with an active tile list the culled variant runs through an
    /// indirect dispatch (two workgroups per active tile).
    fn disp<P: ComputeRecorder>(
        rec: &mut Rec<P>,
        base: &'static str,
        mut flags: u32,
        bufs: &[&Buffer],
        p: Params,
        groups: [u32; 3],
        cull: Option<&CullState>,
    ) {
        let pipes = rec.pipes();
        if let Some(c) = cull {
            flags |= V_CULL;
            // the tile list follows the kernel's own buffers (no allocation: at most 12 + 1)
            let mut b = [bufs[0]; 16];
            b[..bufs.len()].copy_from_slice(bufs);
            b[bufs.len()] = &c.list;
            rec.dispatch_indirect(
                pipes.variant(base, flags),
                &b[..bufs.len() + 1],
                p,
                &c.args,
                0,
            );
        } else {
            rec.dispatch(pipes.variant(base, flags), bufs, p, groups);
        }
    }

    /// Build the active tile list of this step (no-op without culling).
    fn stage_tiles<E: Encoder + ?Sized>(&mut self, enc: &mut E) {
        // the colliders first: kinematic motion, then the tile mask, when either changed
        let margin = self
            .cfg
            .quality
            .cull
            .as_ref()
            .map_or(0.0, |c| c.margin)
            .max(self.cfg.dx);
        self.colliders.encode_prepare(enc, margin);
        let Some(cull) = self.cull.as_mut() else {
            return;
        };
        let Some(cs) = self.cfg.quality.cull.clone() else {
            return;
        };
        {
            let dims = self.cfg.dims;
            let c = &self.cfg;
            let g = &self.g;
            let cur = cull.flip;
            let mut rec = Rec::new(&mut self.ctx, enc);
            let mut p = pd(dims);
            p.a = [0, c.emitters.len() as u32, 0, 0];
            p.f = [cs.species_eps, cs.speed_eps, cs.margin, c.dx];
            rec.dispatch(
                "tile_mark",
                &[
                    &self.c,
                    &g.u,
                    &g.v,
                    &g.w,
                    self.colliders.mask_buffer(),
                    &self.emits,
                    &cull.raw[cur],
                    self.colliders.buffer(),
                ],
                p,
                cull.td,
            );
            rec.fill(&cull.count, 1, 0.0);
            let mut p = Params {
                d: [cull.td[0], cull.td[1], cull.td[2], cull.nt],
                ..Default::default()
            };
            p.a[0] = cs.dilation_tiles;
            rec.dispatch(
                "tile_compact",
                &[
                    &cull.raw[cur],
                    &cull.raw[1 - cur],
                    &cull.act,
                    &cull.list,
                    &cull.count,
                ],
                p,
                groups1(cull.nt),
            );
            rec.dispatch(
                "tile_args",
                &[&cull.count, &cull.args],
                Params::default(),
                [1, 1, 1],
            );
        }
        cull.flip = 1 - cull.flip;
    }

    /// Number of active tiles of the last step and the total tile count (blocking readback; `None` without culling).
    #[cfg(feature = "standalone")]
    pub fn active_tiles(&self) -> Option<(u32, u32)> {
        let c = self.cull.as_ref()?;
        let n: Vec<u32> = self.gpu.read(&c.count, 1);
        Some((n[0], c.nt))
    }

    fn stage_advect<E: Encoder + ?Sized>(&mut self, enc: &mut E, dt: f32, sub: u32) {
        let dims = self.cfg.dims;
        let n = dims[0] * dims[1] * dims[2];
        let fc = face_counts(dims);
        let aq = self.cfg.quality.advection;
        let f16 = self.cfg.quality.f16;
        let cull = self.cull.as_ref();
        let half = self.half.as_ref();
        let mut rec = Rec::new(&mut self.ctx, enc);
        let pn = rec.pipes();
        let h = dt / sub as f32 / self.cfg.dx;
        let gr = groups3(dims);
        let part = self.advect_part;
        let fix = self.cfg.conserve_mass
            && !self.cfg.boundaries.any_open()
            && !self.cfg.species.is_empty()
            && part != 2;
        let np = groups1(n)[0];
        let trace = match aq.trace {
            TraceOrder::Rk2 => 0,
            TraceOrder::Euler => 1,
            TraceOrder::Rk3 => 2,
        };
        let cubic = (aq.interp == Interp::Cubic) as u32;
        fn sum<P: ComputeRecorder>(
            rec: &mut Rec<P>,
            n: u32,
            np: u32,
            c: &Buffer,
            part: &Buffer,
            ms: &Buffer,
            slot: u32,
        ) {
            rec.dispatch(
                "sum4",
                &[c, part],
                Params {
                    d: [n, 0, 0, 0],
                    ..Default::default()
                },
                groups1(n),
            );
            rec.dispatch(
                "scalar4",
                &[part, ms],
                Params {
                    a: [slot, np, 0, 0],
                    ..Default::default()
                },
                [1, 1, 1],
            );
        }
        if fix {
            sum(&mut rec, n, np, &self.c, &self.fpartial, &self.msum, 0);
        }
        let has_sp = !self.cfg.species.is_empty() && part != 2;
        for _ in 0..sub {
            let mut flags = 0u32;
            if f16.velocity {
                let hb = half.expect("f16 buffers");
                for (src, dst, cnt) in [
                    (&self.g.u, &hb.u, fc[0]),
                    (&self.g.v, &hb.v, fc[1]),
                    (&self.g.w, &hb.w, fc[2]),
                ] {
                    rec.dispatch(
                        "pack_f1",
                        &[src, dst],
                        Params {
                            d: [cnt as u32, 0, 0, 0],
                            ..Default::default()
                        },
                        groups1((cnt as u32).div_ceil(2)),
                    );
                }
                flags |= V_HVEL;
            }
            let (tu, tv, tw): (&Buffer, &Buffer, &Buffer) = if f16.velocity {
                let hb = half.unwrap();
                (&hb.u, &hb.v, &hb.w)
            } else {
                (&self.g.u, &self.g.v, &self.g.w)
            };
            // species first, with the velocity of the start of the sub-step
            if has_sp {
                let mut sflags = flags;
                let mut phi: &Buffer = &self.c;
                if f16.species {
                    let hb = half.expect("f16 buffers");
                    rec.dispatch(
                        "pack_v4",
                        &[&self.c, &hb.c],
                        Params {
                            d: [n, 0, 0, 0],
                            ..Default::default()
                        },
                        groups1(n),
                    );
                    sflags |= V_HSPEC;
                    phi = &hb.c;
                }
                let mut p = pd(dims);
                p.f = [h, 1.0, 0.0, 0.0];
                p.a = [0, 0, trace, 0];
                let scheme = self.cfg.species_scheme;
                if scheme == AdvectionScheme::SemiLagrangian {
                    p.a[3] = cubic;
                }
                Self::disp(
                    &mut rec,
                    "advect_scalar",
                    sflags,
                    &[tu, tv, tw, phi, &self.c3, &self.c2],
                    p,
                    gr,
                    cull,
                );
                p.a[3] = 0;
                // the result buffer of the scheme
                let res: &Buffer = match scheme {
                    AdvectionScheme::SemiLagrangian => &self.c2,
                    AdvectionScheme::MacCormack => {
                        p.a[1] = 1;
                        Self::disp(
                            &mut rec,
                            "advect_scalar",
                            sflags,
                            &[tu, tv, tw, phi, &self.c2, &self.c3],
                            p,
                            gr,
                            cull,
                        );
                        &self.c3
                    }
                    AdvectionScheme::Bfecc => {
                        p.a[1] = 2;
                        Self::disp(
                            &mut rec,
                            "advect_scalar",
                            sflags,
                            &[tu, tv, tw, phi, &self.c2, &self.c3],
                            p,
                            gr,
                            cull,
                        );
                        p.a[1] = 3;
                        Self::disp(
                            &mut rec,
                            "advect_scalar",
                            sflags,
                            &[tu, tv, tw, phi, &self.c3, &self.c2],
                            p,
                            gr,
                            cull,
                        );
                        &self.c2
                    }
                };
                if let Some(cl) = cull {
                    rec.dispatch_indirect(
                        pn.variant("copy_tiles4", V_CULL),
                        &[res, &self.c, &cl.list],
                        pd(dims),
                        &cl.args,
                        0,
                    );
                }
                let swap_c3 = scheme == AdvectionScheme::MacCormack;
                if cull.is_none() {
                    if swap_c3 {
                        std::mem::swap(&mut self.c, &mut self.c3);
                    } else {
                        std::mem::swap(&mut self.c, &mut self.c2);
                    }
                }
            }
            if fix {
                sum(&mut rec, n, np, &self.c, &self.fpartial, &self.msum, 1);
                rec.dispatch(
                    "rescale",
                    &[&self.c, &self.msum],
                    Params {
                        d: [n, 0, 0, 0],
                        ..Default::default()
                    },
                    groups1(n),
                );
            }
            if part != 1 {
                let vs = self.cfg.velocity_scheme;
                let g = &self.g;
                let sets: [(&Buffer, &Buffer, &Buffer, [u32; 3]); 3] = [
                    (&g.u, &self.u2, &self.u3, [dims[0] + 1, dims[1], dims[2]]),
                    (&g.v, &self.v2, &self.v3, [dims[0], dims[1] + 1, dims[2]]),
                    (&g.w, &self.w2, &self.w3, [dims[0], dims[1], dims[2] + 1]),
                ];
                let mut results: [&Buffer; 3] = [&self.u2, &self.v2, &self.w2];
                for (a, (old, sl, mcb, fd)) in sets.iter().enumerate() {
                    let mut p = pd(dims);
                    p.a = [a as u32, 0, trace, 0];
                    p.f = [h, aq.mc_strength, 0.0, 0.0];
                    let gv = if cull.is_some() { gr } else { groups3(*fd) };
                    if vs == AdvectionScheme::SemiLagrangian {
                        p.a[3] = cubic;
                    }
                    Self::disp(
                        &mut rec,
                        "advect_vel",
                        flags,
                        &[tu, tv, tw, old, mcb, sl],
                        p,
                        gv,
                        cull,
                    );
                    p.a[3] = 0;
                    results[a] = match vs {
                        AdvectionScheme::SemiLagrangian => sl,
                        AdvectionScheme::MacCormack => {
                            p.a[1] = 1;
                            Self::disp(
                                &mut rec,
                                "advect_vel",
                                flags,
                                &[tu, tv, tw, old, sl, mcb],
                                p,
                                gv,
                                cull,
                            );
                            mcb
                        }
                        AdvectionScheme::Bfecc => {
                            p.a[1] = 2;
                            Self::disp(
                                &mut rec,
                                "advect_vel",
                                flags,
                                &[tu, tv, tw, old, sl, mcb],
                                p,
                                gv,
                                cull,
                            );
                            p.a[1] = 3;
                            Self::disp(
                                &mut rec,
                                "advect_vel",
                                flags,
                                &[tu, tv, tw, old, mcb, sl],
                                p,
                                gv,
                                cull,
                            );
                            sl
                        }
                    };
                }
                if let Some(cl) = cull {
                    let name = pn.variant("copy_tiles_f", V_CULL);
                    for (a, (old, _, _, _)) in sets.iter().enumerate() {
                        let mut p = pd(dims);
                        p.a[0] = a as u32;
                        rec.dispatch_indirect(name, &[results[a], old, &cl.list], p, &cl.args, 0);
                    }
                } else if vs == AdvectionScheme::MacCormack {
                    std::mem::swap(&mut self.g.u, &mut self.u3);
                    std::mem::swap(&mut self.g.v, &mut self.v3);
                    std::mem::swap(&mut self.g.w, &mut self.w3);
                } else {
                    std::mem::swap(&mut self.g.u, &mut self.u2);
                    std::mem::swap(&mut self.g.v, &mut self.v2);
                    std::mem::swap(&mut self.g.w, &mut self.w2);
                }
            }
        }
    }

    fn stage_cells_faces<E: Encoder + ?Sized>(&mut self, enc: &mut E, dt: f32) {
        let dims = self.cfg.dims;
        let c = &self.cfg;
        let cull = self.cull.as_ref();
        let mut rec = Rec::new(&mut self.ctx, enc);
        let g = &self.g;
        let mut p = pd(dims);
        let colls = self.colliders.buffer();
        p.a = [0, c.emitters.len() as u32, 0, 0];
        p.f = [c.ambient_density, dt, c.ambient_viscosity, c.dx];
        Self::disp(
            &mut rec,
            "cell_update",
            0,
            &[
                &self.c,
                &g.label,
                &g.solid,
                &self.rho,
                &self.nu,
                &self.ext,
                colls,
                &self.emits,
                &self.sp,
                self.colliders.mask_buffer(),
            ],
            p,
            groups3(dims),
            cull,
        );
        let mut p = pd(dims);
        p.a = [c.boundaries.mask(), 0, c.emitters.len() as u32, 0];
        p.f = [c.ambient_density, dt, 0.0, c.dx];
        p.g = [c.gravity[0], c.gravity[1], c.gravity[2], 0.0];
        Self::disp(
            &mut rec,
            "faces",
            0,
            &[
                &g.label,
                &g.solid,
                &self.rho,
                &g.u,
                &g.v,
                &g.w,
                &g.bx,
                &g.by,
                &g.bz,
                colls,
                &self.emits,
            ],
            p,
            groups3([dims[0] + 1, dims[1] + 1, dims[2] + 1]),
            cull,
        );
    }

    fn has_viscosity(&self) -> bool {
        self.cfg.viscosity_iters > 0
            && (self.cfg.ambient_viscosity > 0.0
                || self.cfg.species.iter().any(|s| s.viscosity > 0.0))
    }

    fn stage_forces<E: Encoder + ?Sized>(&mut self, enc: &mut E, dt: f32) {
        if self.cfg.vorticity <= 0.0
            && !self.has_viscosity()
            && self.cfg.quality.turbulence.is_none()
        {
            return;
        }
        let dims = self.cfg.dims;
        let dx = self.cfg.dx;
        let visc = self.has_viscosity();
        let iters = self.cfg.viscosity_iters;
        let eps = self.cfg.vorticity;
        let mut rec = Rec::new(&mut self.ctx, enc);
        let g = &self.g;
        if let Some(t) = self.cfg.quality.turbulence {
            let mut p = pd(dims);
            p.a = [t.octaves.clamp(1, 4), t.species_mask as u32, t.seed, 0];
            p.f = [
                dx,
                dt,
                t.strength,
                std::f32::consts::TAU / t.wavelength.max(1e-3),
            ];
            p.g = [self.time, t.drift, t.mask_fraction, 0.0];
            rec.dispatch(
                "turbulence",
                &[&self.c, &g.u, &g.v, &g.w, &g.bx, &g.by, &g.bz],
                p,
                groups3([dims[0] + 1, dims[1] + 1, dims[2] + 1]),
            );
        }
        if eps > 0.0 {
            let mut p = pd(dims);
            p.f[0] = dx;
            rec.dispatch("vorticity", &[&g.u, &g.v, &g.w, &self.om], p, groups3(dims));
            p.f = [dx, dt, eps, 0.0];
            rec.dispatch(
                "confine",
                &[&self.om, &g.u, &g.v, &g.w, &g.bx, &g.by, &g.bz],
                p,
                groups3([dims[0] + 1, dims[1] + 1, dims[2] + 1]),
            );
        }
        if visc {
            let n3 = [
                (&g.u, &self.u2, &self.u3, &g.bx),
                (&g.v, &self.v2, &self.v3, &g.by),
                (&g.w, &self.w2, &self.w3, &g.bz),
            ];
            for (a, (u, x, y, b)) in n3.iter().enumerate() {
                let mut m = dims;
                m[a] += 1;
                let mut p = pd(dims);
                p.a[0] = a as u32;
                p.f[0] = dt / (dx * dx);
                let mut src: &Buffer = u;
                for it in 0..iters {
                    let dst: &Buffer = if it % 2 == 0 { x } else { y };
                    rec.dispatch("viscosity", &[u, src, dst, &self.nu, b], p, groups3(m));
                    src = dst;
                }
                rec.copy(src, u, m[0] * m[1] * m[2]);
            }
        }
    }

    /// The max |velocity| reduction into the projection's word, for a step whose projection did not run (a lagged
    /// step without sweeps): otherwise the gradient kernel already wrote it.
    fn stage_maxvel<E: Encoder + ?Sized>(&mut self, enc: &mut E) {
        let dims = self.cfg.dims;
        let mut rec = Rec::new(&mut self.ctx, enc);
        let mx = self.proj.max_speed_buffer();
        rec.fill(mx, 1, 0.0);
        let g = &self.g;
        rec.dispatch(
            "maxvel",
            &[&g.u, &g.v, &g.w, mx],
            pd(dims),
            groups3([dims[0] + 1, dims[1] + 1, dims[2] + 1]),
        );
    }

    /// Sub-steps for `dt` from the max velocity `umax` (plus `margin` m/s).
    fn substeps_for(&self, dt: f32, umax: f32) -> u32 {
        ((umax * dt / (self.cfg.cfl * self.cfg.dx)).ceil() as u32).clamp(1, self.cfg.max_substeps)
    }

    /// Exact CFL: reads back the max velocity of the previous step (waits for it).
    #[cfg(feature = "standalone")]
    fn pick_substeps(&mut self, dt: f32) -> u32 {
        if let Some(n) = self.cfg.substeps {
            return n.max(1);
        }
        if self.steps == 0 {
            return 1;
        }
        let bits: Vec<u32> = self.gpu.read(self.proj.max_speed_buffer(), 1);
        let umax = f32::from_bits(bits[0]);
        self.last_umax = umax;
        self.substeps_for(dt, umax)
    }

    /// CFL from the newest max velocity read without waiting, plus what the body force can add in one step.
    fn estimate_substeps(&mut self, dt: f32) -> u32 {
        if let Some(n) = self.cfg.substeps {
            return n.max(1);
        }
        if let Some(bits) = self.cfl_read.as_mut().and_then(AsyncWord::poll) {
            self.last_umax = f32::from_bits(bits);
        }
        let margin = self.cfg.max_body_acceleration() * dt;
        self.substeps_for(dt, self.last_umax + margin)
    }

    /// Kinematic colliders move by `velocity * dt`: in `cfg` (where a scene reads them) and on the GPU before the
    /// step's first kernel.
    fn advance_colliders(&mut self, dt: f32) {
        for c in &mut self.cfg.colliders {
            if c.kinematic {
                let v = c.velocity;
                c.translate([v[0] * dt, v[1] * dt, v[2] * dt]);
            }
        }
        self.colliders.advance(dt);
    }

    /// Every stage of one step into `enc`, `mark` between the stages.
    fn record_step<E: Encoder + ?Sized>(
        &mut self,
        enc: &mut E,
        dt: f32,
        sub: u32,
        mark: Mark<'_, E>,
    ) -> Result<(), ProjectionError> {
        let d0 = self.ctx.dispatches;
        mark(enc);
        self.stage_tiles(enc);
        mark(enc);
        self.stage_advect(enc, dt, sub);
        let d1 = self.ctx.dispatches;
        mark(enc);
        self.stage_cells_faces(enc, dt);
        let d2 = self.ctx.dispatches;
        mark(enc);
        self.stage_forces(enc, dt);
        let d3 = self.ctx.dispatches;
        mark(enc);
        let lag = self.cfg.quality.projection.lag.max(1) as u64;
        let projected = if lag == 1 || self.steps.is_multiple_of(lag) {
            self.proj.record(enc, &self.g)?;
            true
        } else if self.cfg.quality.projection.lag_sweeps > 0 {
            let kind = self.proj.kind();
            self.proj.set_kind(ProjectionKind::Rbgs {
                iters: self.cfg.quality.projection.lag_sweeps,
            });
            let r = self.proj.record(enc, &self.g);
            self.proj.set_kind(kind);
            r?;
            true
        } else {
            false
        };
        mark(enc);
        // the gradient kernel of the projection reduced the max velocity already
        if !projected {
            self.stage_maxvel(enc);
        }
        mark(enc);
        self.counts = [d1 - d0, d2 - d1, d3 - d2, self.ctx.dispatches - d3];
        Ok(())
    }

    /// Start a new submission: what was recorded for the previous one is submitted (its parameters are no
    /// longer needed) and a pending max-velocity read starts mapping. Once per submission, before its first
    /// [`FluidSystem::encode_step`].
    pub fn begin_submit(&mut self) {
        self.ctx.reset();
        self.colliders.begin_submit();
        // CPU colliders: what `cfg` holds now (a scene may have changed them); uploaded only when different
        if self.colliders.from_cpu() {
            let colliders = std::mem::take(&mut self.cfg.colliders);
            self.colliders.upload(&colliders);
            self.cfg.colliders = colliders;
        }
        self.proj.begin_submit();
        if let Some(r) = self.cfl_read.as_mut() {
            r.after_submit();
        }
    }

    /// One step of `dt` seconds after `sub` sub-steps were chosen.
    fn encode_with<E: Encoder + ?Sized>(
        &mut self,
        enc: &mut E,
        dt: f32,
        sub: u32,
    ) -> Result<(), ProjectionError> {
        self.last_substeps = sub;
        self.advance_colliders(dt);
        self.record_step(enc, dt, sub, &mut |_| {})?;
        self.ctx.flush();
        self.time += dt;
        self.steps += 1;
        Ok(())
    }

    /// Record one step of `dt` seconds into `enc`, after whatever this submission holds (see
    /// [`FluidSystem::begin_submit`]). Never waits on the GPU: the sub-step count comes from
    /// `FluidConfig::substeps` or from a max-velocity read that arrives without waiting (see the module notes).
    pub fn encode_step<E: Encoder + ?Sized>(
        &mut self,
        enc: &mut E,
        dt: f32,
    ) -> Result<(), ProjectionError> {
        let sub = self.estimate_substeps(dt);
        self.encode_with(enc, dt, sub)?;
        if self.cfg.substeps.is_none() {
            let device = self.gpu.device.clone();
            let read = self
                .cfl_read
                .get_or_insert_with(|| AsyncWord::new(&device, "nf max velocity"));
            read.request(enc, self.proj.max_speed_buffer());
        }
        Ok(())
    }

    /// One step of `dt` seconds: all stages in ONE command encoder and one submit.
    pub fn step(&mut self, dt: f32) {
        self.try_step(dt).expect("projection")
    }
    pub fn try_step(&mut self, dt: f32) -> Result<(), ProjectionError> {
        self.begin_submit();
        let mut enc = self.gpu.device.create_command_encoder(&Default::default());
        // standalone: the exact CFL count (reads the previous step's max velocity back); otherwise the estimate
        // `encode_step` makes without waiting
        #[cfg(feature = "standalone")]
        {
            let sub = self.pick_substeps(dt);
            self.encode_with(&mut enc, dt, sub)?;
        }
        #[cfg(not(feature = "standalone"))]
        self.encode_step(&mut enc, dt)?;
        self.gpu.queue.submit([enc.finish()]);
        if let Some(r) = self.cfl_read.as_mut() {
            r.after_submit();
        }
        Ok(())
    }

    /// Install new quality settings (allocates what they need).
    pub fn set_quality(&mut self, q: QualitySettings) {
        self.cfg.quality = q;
        self.apply_quality();
    }

    fn apply_quality(&mut self) {
        let q = self.cfg.quality.clone();
        self.proj.set_tuning(q.projection.clone());
        let dims = self.cfg.dims;
        let n = (dims[0] * dims[1] * dims[2]) as u64;
        let fc = face_counts(dims);
        if (q.f16.velocity || q.f16.species) && self.half.is_none() {
            let s = |l: &str, c: u64| self.gpu.storage(l, c * 4);
            self.half = Some(HalfBufs {
                u: s("u f16", (fc[0] as u64).div_ceil(2)),
                v: s("v f16", (fc[1] as u64).div_ceil(2)),
                w: s("w f16", (fc[2] as u64).div_ceil(2)),
                c: s("species f16", 2 * n),
            });
        }
        if q.cull.is_some() {
            if let Some(c) = self.cull.as_ref() {
                // restart: the first step after a settings change runs every tile
                let ones = vec![1u32; c.nt as usize];
                self.gpu.upload(&c.raw[0], &ones);
                self.gpu.upload(&c.raw[1], &ones);
            } else {
                let td = [
                    dims[0].div_ceil(8),
                    dims[1].div_ceil(8),
                    dims[2].div_ceil(8),
                ];
                let nt = td[0] * td[1] * td[2];
                assert!(nt <= 32767, "culling supports at most 32767 tiles");
                let gpu = &self.gpu;
                let ones = vec![1u32; nt as usize];
                let raw = [
                    gpu.storage("tile raw a", nt as u64 * 4),
                    gpu.storage("tile raw b", nt as u64 * 4),
                ];
                gpu.upload(&raw[0], &ones);
                gpu.upload(&raw[1], &ones);
                let args = gpu.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("tile args"),
                    size: 16,
                    usage: wgpu::BufferUsages::STORAGE
                        | wgpu::BufferUsages::INDIRECT
                        | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                self.cull = Some(CullState {
                    raw,
                    flip: 0,
                    act: gpu.storage("tile active", nt as u64 * 4),
                    list: gpu.storage("tile list", nt as u64 * 4),
                    count: gpu.storage("tile count", 4),
                    args,
                    td,
                    nt,
                });
            }
        } else {
            self.cull = None;
        }
    }

    /// Dispatches recorded by the last step: (advection, cells+faces, forces, max-velocity, projection).
    pub fn dispatch_counts(&self) -> [usize; 5] {
        [
            self.counts[0],
            self.counts[1],
            self.counts[2],
            self.counts[3],
            self.proj.last_dispatches(),
        ]
    }
}

/// Standalone only: blocking readbacks, per-stage timing and case capture.
#[cfg(feature = "standalone")]
impl FluidSystem {
    pub fn read_species(&self) -> Vec<[f32; 4]> {
        self.gpu.read(&self.c, self.n_cells())
    }
    pub fn read_velocity(&self) -> [Vec<f32>; 3] {
        let fc = self.g.face_counts();
        [
            self.gpu.read(&self.g.u, fc[0]),
            self.gpu.read(&self.g.v, fc[1]),
            self.gpu.read(&self.g.w, fc[2]),
        ]
    }
    pub fn read_labels(&self) -> Vec<u32> {
        self.gpu.read(&self.g.label, self.n_cells())
    }
    pub fn read_extinction(&self) -> Vec<f32> {
        self.gpu.read(&self.ext, self.n_cells())
    }
    pub fn read_density(&self) -> Vec<f32> {
        self.gpu.read(&self.rho, self.n_cells())
    }
    /// Cell-centred speed on the CPU.
    pub fn speed_field(&self) -> Vec<f32> {
        let [u, v, w] = self.read_velocity();
        let d = self.cfg.dims.map(|x| x as usize);
        let mut out = vec![0.0; d[0] * d[1] * d[2]];
        for z in 0..d[2] {
            for y in 0..d[1] {
                for x in 0..d[0] {
                    let i = x + d[0] * (y + d[1] * z);
                    let a = 0.5
                        * (u[x + (d[0] + 1) * (y + d[1] * z)]
                            + u[x + 1 + (d[0] + 1) * (y + d[1] * z)]);
                    let b = 0.5
                        * (v[x + d[0] * (y + (d[1] + 1) * z)]
                            + v[x + d[0] * (y + 1 + (d[1] + 1) * z)]);
                    let c = 0.5 * (w[i] + w[i + d[0] * d[1]]);
                    out[i] = (a * a + b * b + c * c).sqrt();
                }
            }
        }
        out
    }

    /// One stage as its own submission (the per-stage timing and capture functions).
    fn submit_stage(&mut self, f: impl FnOnce(&mut FluidSystem, &mut wgpu::CommandEncoder)) {
        self.ctx.reset();
        self.colliders.begin_submit();
        let mut enc = self.gpu.device.create_command_encoder(&Default::default());
        f(self, &mut enc);
        self.ctx.flush();
        self.gpu.queue.submit([enc.finish()]);
    }

    /// One step with GPU timestamps between the stages (needs `Gpu::timestamps`; zeros otherwise). Blocks until
    /// the step is done. The CFL readback (when `substeps` is `None`) happens before the timed region.
    pub fn step_timed(&mut self, dt: f32) -> GpuStepTimes {
        self.begin_submit();
        let sub = self.pick_substeps(dt);
        self.last_substeps = sub;
        self.advance_colliders(dt);
        let mut timer = self
            .timer
            .take()
            .unwrap_or_else(|| nf_core::GpuTimer::new(&self.gpu, 16));
        timer.reset();
        let mut enc = self.gpu.device.create_command_encoder(&Default::default());
        self.record_step(&mut enc, dt, sub, &mut |e: &mut wgpu::CommandEncoder| {
            timer.mark(e)
        })
        .expect("projection");
        self.ctx.flush();
        timer.resolve(&mut enc);
        self.gpu.queue.submit([enc.finish()]);
        let v = timer.read(&self.gpu);
        self.timer = Some(timer);
        self.time += dt;
        self.steps += 1;
        if v.len() < 6 {
            return GpuStepTimes::default();
        }
        GpuStepTimes {
            tiles_ms: v[0],
            advect_ms: v[1],
            cells_faces_ms: v[2],
            forces_ms: v[3],
            project_ms: v[4],
            maxvel_ms: v[5],
            total_ms: v.iter().sum(),
        }
    }

    /// One real step like `step`, but every finer stage is its own submit bracketed by GPU timestamps (the
    /// advection split into species and velocity, the projection into divergence, solve and gradient). The state
    /// evolves exactly as in `step` (same kernels, same order), only the submits differ, so the sum can exceed
    /// `step_timed`'s total by the cost of the cache/submit boundaries. Assumes `projection.lag == 1` and the default
    /// warm start. Blocks. Zeros without timestamp support.
    pub fn step_timed_fine(&mut self, dt: f32) -> FineStepTimes {
        let sub = self.pick_substeps(dt);
        self.last_substeps = sub;
        self.advance_colliders(dt);
        let mut timer = self
            .timer
            .take()
            .unwrap_or_else(|| nf_core::GpuTimer::new(&self.gpu, 16));
        let mut out = FineStepTimes::default();
        macro_rules! timed {
            ($body:expr) => {{
                timer.reset();
                self.ctx.reset();
                self.colliders.begin_submit();
                let mut enc = self.gpu.device.create_command_encoder(&Default::default());
                timer.mark(&mut enc);
                #[allow(clippy::redundant_closure_call)]
                ($body)(&mut *self, &mut enc);
                timer.mark(&mut enc);
                timer.resolve(&mut enc);
                self.ctx.flush();
                self.gpu.queue.submit([enc.finish()]);
                timer.read(&self.gpu).first().copied().unwrap_or(0.0)
            }};
        }
        out.misc_ms += timed!(|s: &mut FluidSystem, e: &mut wgpu::CommandEncoder| s.stage_tiles(e));
        self.advect_part = 1;
        out.advect_species_ms =
            timed!(|s: &mut FluidSystem, e: &mut wgpu::CommandEncoder| s.stage_advect(e, dt, sub));
        self.advect_part = 2;
        out.advect_velocity_ms =
            timed!(|s: &mut FluidSystem, e: &mut wgpu::CommandEncoder| s.stage_advect(e, dt, sub));
        self.advect_part = 0;
        out.cells_faces_ms =
            timed!(|s: &mut FluidSystem, e: &mut wgpu::CommandEncoder| s.stage_cells_faces(e, dt));
        out.forces_ms =
            timed!(|s: &mut FluidSystem, e: &mut wgpu::CommandEncoder| s.stage_forces(e, dt));
        out.divergence_ms = timed!(|s: &mut FluidSystem, e: &mut wgpu::CommandEncoder| s
            .proj
            .encode_divergence(e, &s.g));
        out.solve_ms = timed!(|s: &mut FluidSystem, e: &mut wgpu::CommandEncoder| s
            .proj
            .encode_neural_solve(e, &s.g)
            .expect("projection"));
        out.gradient_ms = timed!(|s: &mut FluidSystem, e: &mut wgpu::CommandEncoder| s
            .proj
            .encode_gradient(e, &s.g));
        self.timer = Some(timer);
        self.time += dt;
        self.steps += 1;
        out.total_ms = out.advect_species_ms
            + out.advect_velocity_ms
            + out.cells_faces_ms
            + out.forces_ms
            + out.divergence_ms
            + out.solve_ms
            + out.gradient_ms
            + out.misc_ms;
        out
    }

    /// Like `step`, but runs the stages up to the projection, writes the projection case (`NFPC`, with
    /// `q_prev` = warm start and, if `with_ref`, `q_ref` from an Exact solve) and then completes the step.
    pub fn step_capturing(
        &mut self,
        dt: f32,
        path: &std::path::Path,
        with_ref: bool,
    ) -> std::io::Result<()> {
        let sub = self.pick_substeps(dt);
        self.advance_colliders(dt);
        self.submit_stage(|s, e| {
            s.stage_tiles(e);
            s.stage_advect(e, dt, sub);
            s.stage_cells_faces(e, dt);
            s.stage_forces(e, dt);
        });
        let n = self.n_cells();
        let q_prev: Vec<f32> = self.gpu.read(&self.g.q, n);
        let mut enc = self.gpu.device.create_command_encoder(&Default::default());
        self.proj.encode_divergence(&mut enc, &self.g);
        self.gpu.queue.submit([enc.finish()]);
        let q_ref = if with_ref {
            let kind = self.proj.kind();
            self.proj.set_kind(ProjectionKind::Exact);
            let mut enc = self.gpu.device.create_command_encoder(&Default::default());
            self.proj.encode_solve(&mut enc, &self.g);
            self.gpu.queue.submit([enc.finish()]);
            let r: Vec<f32> = self.gpu.read(&self.g.q, n);
            self.gpu.upload(&self.g.q, &q_prev);
            self.proj.set_kind(kind);
            Some(r)
        } else {
            None
        };
        dump_case(&self.gpu, &self.g, path, Some(&q_prev), q_ref.as_deref())?;
        let mut enc = self.gpu.device.create_command_encoder(&Default::default());
        self.proj.encode(&mut enc, &self.g).expect("projection");
        self.gpu.queue.submit([enc.finish()]);
        self.time += dt;
        self.steps += 1;
        Ok(())
    }

    /// Per-stage GPU time (submit + sync wall clock, mean over `reps` back-to-back submissions of each stage;
    /// device timestamp queries are not enabled by `nf_core::Gpu`). Advances the simulation by `reps` steps.
    pub fn time_stages(&mut self, dt: f32, reps: u32) -> StageTimes {
        use std::time::Instant;
        let sub = self.cfg.substeps.unwrap_or(1).max(1);
        self.step(dt); // warm up (pipelines, bind groups)
        self.gpu.sync();
        let mut t = StageTimes::default();
        let run = |sys: &mut FluidSystem,
                   f: &dyn Fn(&mut FluidSystem, &mut wgpu::CommandEncoder)|
         -> f64 {
            sys.gpu.sync();
            let t0 = Instant::now();
            for _ in 0..reps {
                sys.submit_stage(|s, e| f(s, e));
            }
            sys.gpu.sync();
            t0.elapsed().as_secs_f64() * 1e3 / reps as f64
        };
        t.advect_ms = run(self, &|s, e| s.stage_advect(e, dt, sub));
        t.cells_faces_ms = run(self, &|s, e| s.stage_cells_faces(e, dt));
        t.forces_ms = run(self, &|s, e| s.stage_forces(e, dt));
        t.project_ms = run(self, &|s, e| {
            s.proj.encode(e, &s.g).unwrap();
        });
        t.total_ms = t.advect_ms + t.cells_faces_ms + t.forces_ms + t.project_ms;
        t
    }

    /// Sum of each species fraction over fluid cells, in cell volumes.
    pub fn species_totals(&self) -> [f64; 4] {
        let c = self.read_species();
        let mut s = [0.0f64; 4];
        for v in c {
            for k in 0..4 {
                s[k] += v[k] as f64;
            }
        }
        s
    }
}
