//! `LiquidSystem`: particle pool, P2G, grid forces, projection (`nf_solver`), G2P and advection.
//!
//! Sub-step = clear grid, spawn, P2G (fixed-point atomics), normalise + extrapolate, labels + densities, face
//! coefficients + saved velocity + gravity, (viscosity), projection, G2P + RK2 advection + density correction +
//! collisions. See `NOTES.md` for the units and the conventions.
//!
//! Recording: [`LiquidSystem::encode_step`] records one step into any [`nf_core::Encoder`] (a host's frame
//! stream or a `wgpu::CommandEncoder`) and never waits on the GPU; [`LiquidSystem::step`] is the standalone
//! wrapper (one encoder, one submit). Several steps may share one submission (at most
//! [`MAX_STEPS_PER_SUBMIT`]): [`LiquidSystem::begin_submit`] once per submission, then `encode_step` per step.
use crate::config::*;
use crate::kernels::*;
use nf_core::{AsyncWord, Encoder, Gpu};
use nf_solver::{ColliderTable, MacBuffers, Projection};
use std::sync::Arc;
use wgpu::Buffer;

const MAX_EMIT: usize = 16;
const MAX_SUB: usize = 8;
/// Steps one submission may hold (the host's fixed steps of one frame).
pub const MAX_STEPS_PER_SUBMIT: usize = 8;

#[derive(Clone, Debug, Default)]
pub struct StageTimes {
    pub p2g_ms: f64,
    pub grid_ms: f64,
    pub viscosity_ms: f64,
    pub project_ms: f64,
    pub g2p_ms: f64,
    pub substep_ms: f64,
    pub particles: u32,
}

pub struct LiquidSystem {
    pub cfg: LiquidConfig,
    pub gpu: Arc<Gpu>,
    /// the MAC grid shared with the projection (`label`, `u v w`, `bx by bz`, `q`)
    pub g: MacBuffers,
    proj: Projection,
    ctx: Ctx,
    /// `vec4`: xyz position, w species (negative = dead slot, position then far outside the domain)
    pub pos: Buffer,
    /// `vec4`: xyz velocity
    pub vel: Buffer,
    capacity: u32,
    slots: u32,
    head: u32,
    emit_acc: Vec<f32>,
    un: Buffer,
    vn: Buffer,
    wn: Buffer,
    uw: Buffer,
    vw: Buffer,
    ww: Buffer,
    mu: Buffer,
    mv: Buffer,
    mw: Buffer,
    uo: Buffer,
    vo: Buffer,
    wo: Buffer,
    u2: Buffer,
    v2: Buffer,
    w2: Buffer,
    ru: Buffer,
    rv: Buffer,
    rw: Buffer,
    dens: Buffer,
    occ: Buffer,
    rho: Buffer,
    nu: Buffer,
    /// normalised particle density per cell (1 = the seeded density), `f32` per cell
    pub cn: Buffer,
    push: Buffer,
    /// the colliders and their tile mask (`nf_solver::ColliderTable`)
    colliders: ColliderTable,
    /// particle slots appended since the last step, to drop where they start inside a collider
    fresh: Option<(u32, u32)>,
    emits: Buffer,
    sp: Buffer,
    maxs: Buffer,
    speed: AsyncWord,
    rng: u64,
    /// steps recorded since `begin_submit`
    in_submit: usize,
    /// reused per step: emitter table, spawns of a sub-step
    scratch_emits: Vec<[[f32; 4]; 4]>,
    scratch_spawns: Vec<(u32, u32, u32)>,
    pub time: f32,
    pub steps: u64,
    pub last_substeps: u32,
    pub last_umax: f32,
    #[cfg(feature = "standalone")]
    timer: Option<nf_core::GpuTimer>,
}

fn pd(d: [u32; 3]) -> Params {
    Params {
        d: [d[0], d[1], d[2], 0],
        ..Default::default()
    }
}

fn pack_emitter(e: &LiquidEmitter) -> [[f32; 4]; 4] {
    let (kind, c, r, h) = match e.shape {
        EmitterShape::Sphere { centre, radius } => (0.0, centre, radius, [0.0; 3]),
        EmitterShape::Box { centre, half } => (1.0, centre, 0.0, half),
        EmitterShape::Nozzle { centre, radius } => (2.0, centre, radius, [0.0; 3]),
    };
    [
        [kind, e.species as f32, e.jitter, 0.0],
        [c[0], c[1], c[2], r],
        [h[0], h[1], h[2], 0.0],
        [e.velocity[0], e.velocity[1], e.velocity[2], 0.0],
    ]
}

struct Lcg(u64);
impl Lcg {
    fn next(&mut self) -> f32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((self.0 >> 40) as f32) / (1u64 << 24) as f32
    }
}

/// Particles on a jittered `k^3` lattice per cell (`k = round(cbrt(ppc))`, `cfg.particles_per_cell`) wherever
/// `inside` is true, inside `lo..hi` and the domain and outside every collider of `cfg`; `rng` seeds the jitter.
/// CPU only (a host may run it on a worker and hand the points to [`LiquidSystem::append_points`]).
pub fn seed_points(
    cfg: &LiquidConfig,
    rng: u64,
    lo: [f32; 3],
    hi: [f32; 3],
    species: usize,
    inside: impl Fn([f32; 3]) -> bool,
) -> Vec<[f32; 4]> {
    let dx = cfg.dx;
    let ppc = cfg.particles_per_cell.max(1) as i32;
    // a k^3 lattice with k = ceil(cbrt(ppc)); when ppc is not a cube an evenly spread subset of exactly ppc sub-cells is kept
    let k = (ppc as f32).cbrt().ceil().max(1.0) as i32;
    let k3 = k * k * k;
    let dims = cfg.dims;
    let mut rng = Lcg(rng ^ 0x9E3779B97F4A7C15);
    let mut out: Vec<[f32; 4]> = Vec::new();
    let cl = |v: f32, a: u32| ((v / dx).floor() as i32).clamp(0, a as i32 - 1);
    let (c0, c1) = (
        [cl(lo[0], dims[0]), cl(lo[1], dims[1]), cl(lo[2], dims[2])],
        [cl(hi[0], dims[0]), cl(hi[1], dims[1]), cl(hi[2], dims[2])],
    );
    let margin = cfg.collider_margin * dx;
    for cz in c0[2]..=c1[2] {
        for cy in c0[1]..=c1[1] {
            for cx in c0[0]..=c1[0] {
                for sz in 0..k {
                    for sy in 0..k {
                        for sx in 0..k {
                            let i = sx + k * (sy + k * sz);
                            let keep = ((i + 1) * ppc) / k3 > (i * ppc) / k3;
                            let sj = cfg.seed_jitter;
                            let jit = [
                                0.5 + (rng.next() - 0.5) * sj,
                                0.5 + (rng.next() - 0.5) * sj,
                                0.5 + (rng.next() - 0.5) * sj,
                            ];
                            if !keep {
                                continue;
                            }
                            let p = [
                                (cx as f32 + (sx as f32 + jit[0]) / k as f32) * dx,
                                (cy as f32 + (sy as f32 + jit[1]) / k as f32) * dx,
                                (cz as f32 + (sz as f32 + jit[2]) / k as f32) * dx,
                            ];
                            if (0..3).any(|a| p[a] < lo[a] || p[a] > hi[a]) || !inside(p) {
                                continue;
                            }
                            if cfg
                                .colliders
                                .iter()
                                .any(|c| shape_sdf(&c.shape, p) < margin)
                            {
                                continue;
                            }
                            out.push([p[0], p[1], p[2], species as f32]);
                        }
                    }
                }
            }
        }
    }
    out
}

impl LiquidSystem {
    /// A liquid with its own compiled kernels and the solver's shared ones (standalone).
    #[cfg(feature = "standalone")]
    pub fn new(gpu: &Arc<Gpu>, cfg: LiquidConfig) -> LiquidSystem {
        Self::with_pipes(
            gpu,
            &nf_solver::kernels::Pipes::shared(gpu),
            &Pipes::new(gpu),
            cfg,
        )
    }

    /// A liquid recording with already compiled kernels: the solver's (the projection) and the liquid's.
    pub fn with_pipes(
        gpu: &Arc<Gpu>,
        solver: &Arc<nf_solver::kernels::Pipes>,
        pipes: &Arc<Pipes>,
        cfg: LiquidConfig,
    ) -> LiquidSystem {
        assert!(
            !cfg.species.is_empty() && cfg.species.len() <= 4,
            "1..=4 species"
        );
        assert!(cfg.emitters.len() <= MAX_EMIT);
        let nsub_max = match cfg.substeps {
            Substeps::Fixed(n) => n as usize,
            Substeps::Adaptive { max, .. } => max as usize,
        };
        assert!((1..=MAX_SUB).contains(&nsub_max), "1..={MAX_SUB} sub-steps");
        let dims = cfg.dims;
        let n = (dims[0] * dims[1] * dims[2]) as u64;
        let fc = nf_solver::face_counts(dims);
        let mut g = MacBuffers::new(gpu, dims);
        g.singular = false;
        let s = |l: &str, c: u64| gpu.storage(l, c * 4);
        let mut proj = Projection::with_pipes(gpu, solver, dims, cfg.projection);
        proj.coarse_damp = cfg.coarse_damp;
        let cap = cfg.capacity;
        let pos = gpu.storage("liquid pos", cap as u64 * 16);
        let vel = gpu.storage("liquid vel", cap as u64 * 16);
        // Slots past `particle_slots()` are never read by the solver (every kernel runs over the used slots and
        // the pool fills in order). Standalone tools that read the whole pool see them dead and far outside.
        #[cfg(feature = "standalone")]
        {
            let dead = vec![[-1.0e4f32, -1.0e4, -1.0e4, -1.0]; cap as usize];
            gpu.upload(&pos, &dead);
        }
        let sp_buf = gpu.storage("liquid species", 32);
        let mut sp = [[cfg.rho_ref(); 4], [0.0; 4]];
        for (k, spc) in cfg.species.iter().enumerate() {
            sp[0][k] = spc.density;
            sp[1][k] = spc.viscosity;
        }
        gpu.upload(&sp_buf, &sp);
        let emit_acc = vec![0.0; cfg.emitters.len()];
        let rng = cfg.seed;
        let mut colliders = ColliderTable::new(gpu, solver, dims, cfg.dx, cfg.max_colliders);
        colliders.upload(&cfg.colliders);
        LiquidSystem {
            gpu: gpu.clone(),
            ctx: Ctx::new(gpu, pipes),
            proj,
            pos,
            vel,
            capacity: cap,
            slots: 0,
            head: 0,
            emit_acc,
            un: s("un", fc[0] as u64),
            vn: s("vn", fc[1] as u64),
            wn: s("wn", fc[2] as u64),
            uw: s("uw", fc[0] as u64),
            vw: s("vw", fc[1] as u64),
            ww: s("ww", fc[2] as u64),
            mu: s("mu", fc[0] as u64),
            mv: s("mv", fc[1] as u64),
            mw: s("mw", fc[2] as u64),
            uo: s("uo", fc[0] as u64),
            vo: s("vo", fc[1] as u64),
            wo: s("wo", fc[2] as u64),
            u2: s("u2", fc[0] as u64),
            v2: s("v2", fc[1] as u64),
            w2: s("w2", fc[2] as u64),
            ru: s("ru", fc[0] as u64),
            rv: s("rv", fc[1] as u64),
            rw: s("rw", fc[2] as u64),
            dens: s("dens", 4 * n),
            occ: s("occ", n),
            rho: s("rho", n),
            nu: s("nu", n),
            cn: s("cn", n),
            push: s("push", 4 * n),
            colliders,
            fresh: None,
            emits: gpu.storage("liquid emitters", (MAX_EMIT * 64) as u64),
            sp: sp_buf,
            maxs: gpu.storage("liquid maxspeed", 4),
            speed: AsyncWord::new(&gpu.device, "liquid speed readback"),
            rng,
            in_submit: 0,
            scratch_emits: Vec::with_capacity(MAX_EMIT),
            scratch_spawns: Vec::with_capacity(MAX_EMIT),
            g,
            cfg,
            time: 0.0,
            steps: 0,
            last_substeps: 1,
            last_umax: 0.0,
            #[cfg(feature = "standalone")]
            timer: None,
        }
    }

    // ---------------------------------------------------------------- seeding

    /// Particles on a jittered `k^3` lattice per cell (see [`seed_points`]) wherever `inside` is true. Returns
    /// the number added. Call before stepping.
    pub fn seed_region(
        &mut self,
        lo: [f32; 3],
        hi: [f32; 3],
        species: usize,
        velocity: [f32; 3],
        inside: impl Fn([f32; 3]) -> bool,
    ) -> usize {
        let out = seed_points(&self.cfg, self.rng, lo, hi, species, inside);
        self.rng = self.rng.wrapping_add(0x1234_5678_9ABC);
        self.append_points(&out, velocity)
    }
    pub fn seed_box(
        &mut self,
        lo: [f32; 3],
        hi: [f32; 3],
        species: usize,
        velocity: [f32; 3],
    ) -> usize {
        self.seed_region(lo, hi, species, velocity, |_| true)
    }
    pub fn seed_sphere(
        &mut self,
        c: [f32; 3],
        r: f32,
        species: usize,
        velocity: [f32; 3],
    ) -> usize {
        let lo = [c[0] - r, c[1] - r, c[2] - r];
        let hi = [c[0] + r, c[1] + r, c[2] + r];
        self.seed_region(lo, hi, species, velocity, move |p| {
            (0..3).map(|a| (p[a] - c[a]).powi(2)).sum::<f32>() <= r * r
        })
    }
    /// Seed where `f(p) < 0` inside the box `lo..hi`.
    pub fn seed_sdf(
        &mut self,
        lo: [f32; 3],
        hi: [f32; 3],
        species: usize,
        velocity: [f32; 3],
        f: impl Fn([f32; 3]) -> f32,
    ) -> usize {
        self.seed_region(lo, hi, species, velocity, move |p| f(p) < 0.0)
    }
    /// Add particles (`xyz`, species in `w`) with one velocity after the used slots; returns how many fit. One
    /// upload, applied before the next submission.
    pub fn append_points(&mut self, ps: &[[f32; 4]], velocity: [f32; 3]) -> usize {
        let room = (self.capacity - self.slots) as usize;
        let ps = &ps[..ps.len().min(room)];
        if ps.is_empty() {
            return 0;
        }
        let off = self.slots as u64 * 16;
        self.gpu
            .queue
            .write_buffer(&self.pos, off, bytemuck::cast_slice(ps));
        let v = vec![[velocity[0], velocity[1], velocity[2], 0.0f32]; ps.len()];
        self.gpu
            .queue
            .write_buffer(&self.vel, off, bytemuck::cast_slice(&v));
        let start = self.fresh.map_or(self.slots, |(s, _)| s);
        self.slots += ps.len() as u32;
        self.fresh = Some((start, self.slots));
        self.head = self.slots % self.capacity;
        ps.len()
    }

    // ---------------------------------------------------------------- scene changes

    /// Replace the colliders (at most `cfg.max_colliders`; more are dropped, in order). Applies from the next
    /// recorded step. A host that writes the colliders on the GPU uses [`LiquidSystem::colliders`] instead.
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
    /// Change the gravity (metres per second squared, in the grid's axes).
    pub fn set_gravity(&mut self, g: [f32; 3]) {
        self.cfg.gravity = g;
    }
    /// Replace the emitters (at most 16; an emitter's fractional particle count restarts at 0).
    pub fn set_emitters(&mut self, emitters: &[LiquidEmitter]) {
        self.cfg.emitters.clear();
        self.cfg
            .emitters
            .extend_from_slice(&emitters[..emitters.len().min(MAX_EMIT)]);
        self.emit_acc.clear();
        self.emit_acc.resize(self.cfg.emitters.len(), 0.0);
    }

    // ---------------------------------------------------------------- accessors

    /// Slots in use (alive or dead); the renderer's `count`.
    pub fn particle_slots(&self) -> u32 {
        self.slots
    }
    pub fn capacity(&self) -> u32 {
        self.capacity
    }
    pub fn particle_buffer(&self) -> &Buffer {
        &self.pos
    }
    /// Normalised particle density per cell (`f32`, 1 = seeded density; the free surface is where it falls through ~0.5).
    pub fn density_buffer(&self) -> &Buffer {
        &self.cn
    }
    /// Bytes of the parameter arena pages the system's recording holds.
    pub fn arena_bytes(&self) -> u64 {
        self.ctx.arena_bytes()
    }

    // ---------------------------------------------------------------- stepping

    fn substep_count(&mut self, dt: f32) -> u32 {
        match self.cfg.substeps {
            Substeps::Fixed(n) => n,
            Substeps::Adaptive { cfl, max } => {
                if let Some(bits) = self.speed.poll() {
                    self.last_umax = f32::from_bits(bits);
                }
                let g = (self.cfg.gravity.iter().map(|v| v * v).sum::<f32>()).sqrt();
                let u = self.last_umax + g * dt;
                ((u * dt / (cfl * self.cfg.dx)).ceil() as u32).clamp(1, max)
            }
        }
    }

    /// Start a new submission: what was recorded for the previous one is submitted (its parameters are no
    /// longer needed) and a pending speed read starts mapping. Once per submission, before its first
    /// [`LiquidSystem::encode_step`].
    pub fn begin_submit(&mut self) {
        self.ctx.reset();
        self.proj.begin_submit();
        self.speed.after_submit();
        self.in_submit = 0;
        self.colliders.begin_submit();
        // CPU colliders: what `cfg` holds now (a scene may have changed them); uploaded only when different
        if self.colliders.from_cpu() {
            let colliders = std::mem::take(&mut self.cfg.colliders);
            self.colliders.upload(&colliders);
            self.cfg.colliders = colliders;
        }
    }

    /// Record one step of `dt` seconds into `enc`, after whatever this submission holds (see
    /// [`LiquidSystem::begin_submit`]). Never waits on the GPU (`Substeps::Adaptive` uses a speed read one or
    /// more steps old, plus what gravity adds in one step).
    pub fn encode_step<E: Encoder + ?Sized>(&mut self, enc: &mut E, dt: f32) {
        assert!(
            self.in_submit < MAX_STEPS_PER_SUBMIT,
            "at most {MAX_STEPS_PER_SUBMIT} liquid steps per submission"
        );
        let nsub = self.substep_count(dt);
        self.last_substeps = nsub;
        let dts = dt / nsub as f32;
        self.upload_emitters();
        enc.clear_buffer(&self.maxs, 0, None);
        let mut spawns = std::mem::take(&mut self.scratch_spawns);
        for s in 0..nsub {
            self.plan_spawns(dts, self.time + s as f32 * dts, &mut spawns);
            // kinematic motion of the last sub-step, then the tile mask, when either changed
            let margin = self.collider_query_margin();
            self.colliders.encode_prepare(enc, margin);
            self.encode_cull_fresh(enc);
            self.encode_substep(enc, dts, &spawns);
            self.colliders.advance(dts);
        }
        self.scratch_spawns = spawns;
        if matches!(self.cfg.substeps, Substeps::Adaptive { .. }) {
            self.speed.request(enc, &self.maxs);
        }
        self.ctx.flush();
        for c in self.cfg.colliders.iter_mut() {
            if c.kinematic {
                c.translate([c.velocity[0] * dt, c.velocity[1] * dt, c.velocity[2] * dt]);
            }
        }
        self.in_submit += 1;
        self.time += dt;
        self.steps += 1;
    }

    /// Advance by `dt` seconds: one command encoder, one submit, no blocking readback.
    pub fn step(&mut self, dt: f32) {
        // the speed read of the previous step: its callback runs when the device is polled (never waits)
        let _ = self.gpu.device.poll(wgpu::PollType::Poll);
        self.begin_submit();
        let mut enc = self.gpu.device.create_command_encoder(&Default::default());
        self.encode_step(&mut enc, dt);
        self.gpu.queue.submit([enc.finish()]);
        self.speed.after_submit();
    }

    /// How far from its tile a collider query reaches: the particle margin, the solid-cell push (0.95 cells) and
    /// the gradient's half step (0.25 cells), with room to spare.
    fn collider_query_margin(&self) -> f32 {
        (self.cfg.collider_margin.max(0.95) + 0.5) * self.cfg.dx
    }

    /// Particles appended since the last step that start within the collider margin of a collider are dropped
    /// (one dispatch over the appended slots, once).
    fn encode_cull_fresh<E: Encoder + ?Sized>(&mut self, enc: &mut E) {
        let Some((start, end)) = self.fresh.take() else {
            return;
        };
        if end <= start {
            return;
        }
        let dims = self.cfg.dims;
        let dx = self.cfg.dx;
        let mut rec = Rec::new(&mut self.ctx, enc);
        let p = Params {
            d: [dims[0], dims[1], dims[2], 0],
            a: [start, end, 0, 0],
            f: [dx, 1.0 / dx, 0.0, 0.0],
            g: [self.cfg.collider_margin * dx, 0.0, 0.0, 0.0],
        };
        rec.dispatch(
            "cull_fill",
            &[
                &self.pos,
                &self.vel,
                self.colliders.buffer(),
                self.colliders.mask_buffer(),
            ],
            p,
            pgroups(end - start),
        );
    }

    /// The emitter table.
    fn upload_emitters(&mut self) {
        let es = &mut self.scratch_emits;
        es.clear();
        es.extend(self.cfg.emitters.iter().map(pack_emitter));
        if !es.is_empty() {
            self.gpu
                .queue
                .write_buffer(&self.emits, 0, bytemuck::cast_slice(es));
        }
    }

    /// New particles of each emitter for one sub-step (CPU only: rate times dt, no readback).
    fn plan_spawns(&mut self, dts: f32, t: f32, out: &mut Vec<(u32, u32, u32)>) {
        out.clear();
        for (i, e) in self.cfg.emitters.iter().enumerate() {
            if t < e.start || t >= e.stop {
                continue;
            }
            self.emit_acc[i] += e.rate * dts;
            let n = self.emit_acc[i].floor();
            self.emit_acc[i] -= n;
            let n = (n as u32).min(self.capacity);
            if n == 0 {
                continue;
            }
            out.push((i as u32, self.head, n));
            self.head = ((self.head as u64 + n as u64) % self.capacity as u64) as u32;
            self.slots = (self.slots as u64 + n as u64).min(self.capacity as u64) as u32;
        }
    }

    fn encode_substep<E: Encoder + ?Sized>(
        &mut self,
        enc: &mut E,
        dt: f32,
        spawns: &[(u32, u32, u32)],
    ) {
        self.encode_p2g(enc, dt, spawns);
        self.encode_grid(enc, dt);
        self.encode_visc(enc, dt);
        self.proj.record(enc, &self.g).expect("projection");
        self.encode_g2p(enc, dt);
    }

    fn encode_p2g<E: Encoder + ?Sized>(
        &mut self,
        enc: &mut E,
        dt: f32,
        spawns: &[(u32, u32, u32)],
    ) {
        for b in [
            &self.un, &self.vn, &self.wn, &self.uw, &self.vw, &self.ww, &self.dens, &self.occ,
        ] {
            enc.clear_buffer(b, 0, None);
        }
        let dims = self.cfg.dims;
        let dx = self.cfg.dx;
        let seed = (self.steps as u32)
            .wrapping_mul(7919)
            .wrapping_add(self.rng as u32);
        let mut rec = Rec::new(&mut self.ctx, enc);
        for &(e, head, n) in spawns {
            let p = Params {
                d: [n, head, self.capacity, e],
                a: [seed.wrapping_add(e), 0, 0, 0],
                f: [dt, 0.0, 0.0, 0.0],
                ..Default::default()
            };
            rec.dispatch("spawn", &[&self.pos, &self.vel, &self.emits], p, pgroups(n));
        }
        let mut p = pd(dims);
        p.a[0] = self.slots;
        p.f = [dx, 1.0 / dx, 0.0, 0.0];
        rec.dispatch(
            "p2g",
            &[
                &self.pos, &self.vel, &self.un, &self.vn, &self.wn, &self.uw, &self.vw, &self.ww,
                &self.dens, &self.occ,
            ],
            p,
            pgroups(self.slots),
        );
    }

    fn encode_grid<E: Encoder + ?Sized>(&mut self, enc: &mut E, dt: f32) {
        let dims = self.cfg.dims;
        let dx = self.cfg.dx;
        let (colls, cmask) = (self.colliders.buffer(), self.colliders.mask_buffer());
        let node = groups3([dims[0] + 1, dims[1] + 1, dims[2] + 1]);
        let cell = groups3(dims);
        let mut rec = Rec::new(&mut self.ctx, enc);
        let base = |a: [u32; 4], f: [f32; 4]| Params {
            d: [dims[0], dims[1], dims[2], 0],
            a,
            f,
            g: [0.0; 4],
        };
        rec.dispatch(
            "normalize",
            &[
                &self.un, &self.vn, &self.wn, &self.uw, &self.vw, &self.ww, &self.g.u, &self.g.v,
                &self.g.w, &self.mu, &self.mv, &self.mw,
            ],
            base([0; 4], [dx, 1.0 / dx, 0.0, 0.0]),
            node,
        );
        let ppc = self.cfg.particles_per_cell as f32;
        rec.dispatch(
            "cells",
            &[
                &self.occ,
                &self.dens,
                colls,
                &self.g.label,
                &self.g.solid,
                &self.rho,
                &self.nu,
                &self.cn,
                &self.sp,
                cmask,
            ],
            base([0; 4], [dx, 1.0 / dx, ppc, self.cfg.rho_ref()]),
            cell,
        );
        if self.cfg.density_correction > 0.0 {
            rec.dispatch(
                "push",
                &[&self.cn, &self.g.label, &self.push],
                base([0; 4], [dx, 1.0 / dx, self.cfg.density_threshold, 0.0]),
                cell,
            );
        }
        for k in 1..=self.cfg.extrapolation_layers {
            rec.dispatch(
                "extrap",
                &[
                    &self.g.label,
                    &self.mu,
                    &self.mv,
                    &self.mw,
                    &self.g.u,
                    &self.g.v,
                    &self.g.w,
                ],
                base([k, 0, 0, 0], [dx, 1.0 / dx, 0.0, 0.0]),
                node,
            );
        }
        let mut p = base(
            [self.cfg.boundaries.mask(), 0, 0, 0],
            [dx, 1.0 / dx, dt, self.cfg.rho_ref()],
        );
        p.g = [
            self.cfg.gravity[0],
            self.cfg.gravity[1],
            self.cfg.gravity[2],
            0.0,
        ];
        rec.dispatch(
            "faces",
            &[
                &self.g.label,
                &self.g.solid,
                &self.rho,
                colls,
                &self.g.u,
                &self.g.v,
                &self.g.w,
                &self.uo,
                &self.vo,
                &self.wo,
                &self.g.bx,
                &self.g.by,
                &self.g.bz,
            ],
            p,
            node,
        );
    }

    fn viscous(&self) -> bool {
        self.cfg.viscosity_iters > 0 && self.cfg.species.iter().any(|s| s.viscosity > 0.0)
    }

    fn encode_visc<E: Encoder + ?Sized>(&mut self, enc: &mut E, dt: f32) {
        if !self.viscous() {
            return;
        }
        let fc = self.g.face_counts();
        enc.copy_buffer(&self.g.u, 0, &self.ru, 0, fc[0] as u64 * 4);
        enc.copy_buffer(&self.g.v, 0, &self.rv, 0, fc[1] as u64 * 4);
        enc.copy_buffer(&self.g.w, 0, &self.rw, 0, fc[2] as u64 * 4);
        let dims = self.cfg.dims;
        let dx = self.cfg.dx;
        let iters = self.cfg.viscosity_iters.div_ceil(2) * 2;
        let node = groups3([dims[0] + 1, dims[1] + 1, dims[2] + 1]);
        let mut rec = Rec::new(&mut self.ctx, enc);
        let mut p = pd(dims);
        p.f = [dx, 1.0 / dx, dt / (dx * dx), 0.0];
        for it in 0..iters {
            let (a, b) = if it % 2 == 0 {
                (
                    [&self.g.u, &self.g.v, &self.g.w],
                    [&self.u2, &self.v2, &self.w2],
                )
            } else {
                (
                    [&self.u2, &self.v2, &self.w2],
                    [&self.g.u, &self.g.v, &self.g.w],
                )
            };
            rec.dispatch(
                "visc",
                &[
                    &self.ru,
                    &self.rv,
                    &self.rw,
                    a[0],
                    a[1],
                    a[2],
                    b[0],
                    b[1],
                    b[2],
                    &self.g.bx,
                    &self.g.by,
                    &self.g.bz,
                    &self.nu,
                    &self.g.label,
                ],
                p,
                node,
            );
        }
    }

    fn encode_g2p<E: Encoder + ?Sized>(&mut self, enc: &mut E, dt: f32) {
        let dims = self.cfg.dims;
        let dx = self.cfg.dx;
        let mut rec = Rec::new(&mut self.ctx, enc);
        let p = Params {
            d: [dims[0], dims[1], dims[2], 0],
            a: [self.slots, 0, 0, self.cfg.boundaries.mask()],
            f: [dx, 1.0 / dx, self.cfg.flip_ratio, dt],
            g: [
                self.cfg.collider_margin * dx,
                self.cfg.friction,
                self.cfg.max_speed,
                self.cfg.density_correction * dx,
            ],
        };
        rec.dispatch(
            "g2p",
            &[
                &self.pos,
                &self.vel,
                &self.g.u,
                &self.g.v,
                &self.g.w,
                &self.uo,
                &self.vo,
                &self.wo,
                &self.push,
                &self.g.label,
                self.colliders.buffer(),
                &self.maxs,
                self.colliders.mask_buffer(),
            ],
            p,
            pgroups(self.slots),
        );
    }
}

/// Standalone only: blocking readbacks and timing.
#[cfg(feature = "standalone")]
impl LiquidSystem {
    /// Blocking readback of the position/species of every used slot.
    pub fn read_particles(&self) -> Vec<[f32; 4]> {
        if self.slots == 0 {
            return vec![];
        }
        self.gpu.read(&self.pos, self.slots as usize)
    }
    pub fn read_velocities(&self) -> Vec<[f32; 4]> {
        if self.slots == 0 {
            return vec![];
        }
        self.gpu.read(&self.vel, self.slots as usize)
    }
    pub fn alive_count(&self) -> usize {
        self.read_particles().iter().filter(|p| p[3] >= 0.0).count()
    }
    pub fn read_labels(&self) -> Vec<u32> {
        self.gpu.read(&self.g.label, self.g.n_cells())
    }
    /// Fluid volume from the particles: each particle spreads trilinearly on the cell centres, a cell counts
    /// `min(1, weight / ppc)` (cubic metres). Compression (clumping) and loss both lower it.
    pub fn volume_estimate(&self) -> f64 {
        let ps = self.read_particles();
        volume_of(&ps, self.cfg.dims, self.cfg.dx, self.cfg.particles_per_cell)
    }

    /// `step` with GPU timestamps around the whole step: returns the GPU milliseconds (0 without timestamp support).
    /// Blocks until the step is done.
    pub fn step_timed(&mut self, dt: f32) -> f64 {
        let _ = self.gpu.device.poll(wgpu::PollType::Poll);
        self.begin_submit();
        let mut enc = self.gpu.device.create_command_encoder(&Default::default());
        let mut timer = self
            .timer
            .take()
            .unwrap_or_else(|| nf_core::GpuTimer::new(&self.gpu, 4));
        timer.reset();
        timer.mark(&mut enc);
        self.encode_step(&mut enc, dt);
        timer.mark(&mut enc);
        timer.resolve(&mut enc);
        self.gpu.queue.submit([enc.finish()]);
        self.speed.after_submit();
        let ms = timer.read(&self.gpu).first().copied().unwrap_or(0.0);
        self.timer = Some(timer);
        ms
    }

    /// One stage of one sub-step (emitters not run).
    fn stage(&mut self, enc: &mut wgpu::CommandEncoder, dt: f32, st: u8) {
        match st {
            0 => self.encode_p2g(enc, dt, &[]),
            1 => self.encode_grid(enc, dt),
            2 => self.encode_visc(enc, dt),
            3 => self.proj.record(enc, &self.g).expect("projection"),
            _ => self.encode_g2p(enc, dt),
        }
    }

    /// One stage as its own submission.
    fn submit_stage(&mut self, dt: f32, st: u8, timer: Option<&mut nf_core::GpuTimer>) {
        self.ctx.reset();
        self.colliders.begin_submit();
        self.proj.begin_submit();
        let mut enc = self.gpu.device.create_command_encoder(&Default::default());
        let margin = self.collider_query_margin();
        self.colliders.encode_prepare(&mut enc, margin);
        match timer {
            Some(t) => {
                t.mark(&mut enc);
                self.stage(&mut enc, dt, st);
                t.mark(&mut enc);
                t.resolve(&mut enc);
            }
            None => self.stage(&mut enc, dt, st),
        }
        self.ctx.flush();
        self.gpu.queue.submit([enc.finish()]);
    }

    /// Wall-clock time per stage of one sub-step (each stage submitted `reps` times back to back, then synced;
    /// the median of 5 such measurements). Includes submit overhead; the GPU may be shared. Emitters are not run.
    pub fn time_stages(&mut self, dt: f32, reps: u32) -> StageTimes {
        use std::time::Instant;
        self.upload_emitters();
        let mut out = StageTimes {
            particles: self.slots,
            ..Default::default()
        };
        let mut total = 0.0;
        for st in 0u8..5 {
            let mut samples = vec![];
            for _ in 0..5 {
                self.gpu.sync();
                let t0 = Instant::now();
                for _ in 0..reps {
                    self.submit_stage(dt, st, None);
                }
                self.gpu.sync();
                samples.push(t0.elapsed().as_secs_f64() * 1000.0 / reps as f64);
            }
            samples.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let m = samples[2];
            total += m;
            match st {
                0 => out.p2g_ms = m,
                1 => out.grid_ms = m,
                2 => out.viscosity_ms = m,
                3 => out.project_ms = m,
                _ => out.g2p_ms = m,
            }
        }
        out.substep_ms = total;
        out
    }

    /// GPU time (timestamp queries) of each stage of one sub-step: every stage in its own submit, `reps` times, the
    /// median of the samples. Emitters are not run; the state is not advanced by the stages (they re-run on it).
    /// Returns (p2g, grid, viscosity, projection, g2p) in ms; zeros without timestamp support.
    pub fn time_stages_gpu(&mut self, dt: f32, reps: u32) -> StageTimes {
        self.upload_emitters();
        let mut timer = nf_core::GpuTimer::new(&self.gpu, 2);
        let mut out = StageTimes {
            particles: self.slots,
            ..Default::default()
        };
        let mut total = 0.0;
        for st in 0u8..5 {
            let mut samples = vec![];
            for i in 0..reps + 3 {
                timer.reset();
                self.submit_stage(dt, st, Some(&mut timer));
                let t = timer.read(&self.gpu);
                if i >= 3 {
                    if let Some(t) = t.first() {
                        samples.push(*t);
                    }
                }
            }
            samples.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let m = samples.get(samples.len() / 2).copied().unwrap_or(0.0);
            total += m;
            match st {
                0 => out.p2g_ms = m,
                1 => out.grid_ms = m,
                2 => out.viscosity_ms = m,
                3 => out.project_ms = m,
                _ => out.g2p_ms = m,
            }
        }
        out.substep_ms = total;
        out
    }
}

/// Volume estimate of a particle list (see `LiquidSystem::volume_estimate`).
pub fn volume_of(ps: &[[f32; 4]], dims: [u32; 3], dx: f32, ppc: u32) -> f64 {
    let (nx, ny, nz) = (dims[0] as i32, dims[1] as i32, dims[2] as i32);
    let mut w = vec![0.0f32; (nx * ny * nz) as usize];
    for p in ps {
        if p[3] < 0.0 {
            continue;
        }
        let s = [p[0] / dx - 0.5, p[1] / dx - 0.5, p[2] / dx - 0.5];
        let b = [
            s[0].floor() as i32,
            s[1].floor() as i32,
            s[2].floor() as i32,
        ];
        let f = [s[0] - b[0] as f32, s[1] - b[1] as f32, s[2] - b[2] as f32];
        for c in 0..8 {
            let o = [c & 1, (c >> 1) & 1, (c >> 2) & 1];
            let q = [b[0] + o[0], b[1] + o[1], b[2] + o[2]];
            if q[0] < 0 || q[1] < 0 || q[2] < 0 || q[0] >= nx || q[1] >= ny || q[2] >= nz {
                continue;
            }
            let wt: f32 = (0..3)
                .map(|a| if o[a] == 1 { f[a] } else { 1.0 - f[a] })
                .product();
            w[(q[0] + nx * (q[1] + ny * q[2])) as usize] += wt;
        }
    }
    let cell = (dx as f64).powi(3);
    w.iter()
        .map(|&x| (x as f64 / ppc as f64).min(1.0) * cell)
        .sum()
}
