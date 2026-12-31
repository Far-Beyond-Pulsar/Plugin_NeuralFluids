//! The pressure projection of DESIGN.md: `A q = D`, `u' = u + beta (q_hi - q_lo)`.
//!
//! Sign note: with `D = sum sign*u` and `A` the positive operator of DESIGN.md, the velocity update that
//! makes the result divergence free is `u' = u + beta (q_hi - q_lo)` (so `q = -dt/dx * p`); the DESIGN text
//! writes a minus sign, which would double the divergence.
//!
//! Multigrid (used by `Multigrid` and, as preconditioner, by `Exact`):
//! * coarsening: 2x2x2 blocks (ceil for odd dims) until every dim is <= 8; the coarsest level (<= 512
//!   cells) is solved by `coarse_sweeps` red-black sweeps inside ONE workgroup (shared memory).
//! * coarse operator: re-discretisation. Coarse label = AIR if any child is AIR (the free surface stays a Dirichlet boundary; FLUID-if-any-child made the V-cycle diverge with interior AIR, see tests), else FLUID if any child is FLUID, else
//!   SOLID. Coarse face coefficient = mean of the (up to 4) fine faces it covers, 0 next to a
//!   coarse SOLID cell. (This is the harmonic-free "parallel resistors" average; it is exact for beta
//!   constant across the face.)
//! * restriction: block sum times 1/2 (`4 * average`: the coarse operator is the fine one with h doubled, so
//!   `A_c ~ 4 A_f`), fused with the fine residual; prolongation: cell-centred trilinear (3/4,1/4 weights),
//!   renormalised over coarse neighbours that are not SOLID, AIR neighbours counting with value 0.
//! * smoother: red-black Gauss-Seidel, pre: red,black; post: black,red (symmetric V-cycle).
//!
//! `Exact` = flexible (Polak-Ribiere) preconditioned CG with one V(2,2) cycle as preconditioner, all scalar
//! logic on the GPU, convergence guarded by a device-side flag (kernels turn into no-ops once converged).
use crate::kernels::*;
use crate::mac::*;
use crate::quality::*;
use nf_core::{ComputeRecorder, Encoder, Gpu};
use std::sync::Arc;
use wgpu::{Buffer, CommandEncoder};

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ProjectionKind {
    Jacobi {
        iters: u32,
    },
    Rbgs {
        iters: u32,
    },
    Multigrid {
        vcycles: u32,
        pre: u32,
        post: u32,
    },
    /// A network pass (installed with `set_neural_pass`) writes `q` from `D`, then `polish_sweeps` RBGS sweeps
    /// (warm started from the network output) finish. Returns `NeuralUnavailable` until a pass is installed.
    Neural {
        polish_sweeps: u32,
    },
    /// GPU preconditioned CG to a relative residual of 1e-6 (reference mode, tests).
    Exact,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProjectionError {
    /// `ProjectionKind::Neural` without an installed `NeuralPass`.
    NeuralUnavailable,
}
impl std::fmt::Display for ProjectionError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "neural projection is not implemented in nf_solver: no NeuralPass installed"
        )
    }
}
impl std::error::Error for ProjectionError {}

/// Slot for the learned pressure pass. Contract: reads `g.label, g.bx, g.by, g.bz, g.d` (D already mean
/// subtracted for a singular domain) and `g.q` (warm start), records its own passes into `enc` and writes
/// the predicted `g.q` (zero outside FLUID cells). Polish sweeps and the gradient subtraction follow.
pub trait NeuralPass: Send + Sync {
    fn encode(&mut self, enc: &mut CommandEncoder, g: &MacBuffers);
}

#[derive(Clone, Copy, Debug, Default)]
pub struct ProjectionStats {
    pub max_d: f32,
    pub max_residual: f32,
    pub max_div_after: f32,
    pub l2_d: f64,
    pub l2_residual: f64,
}

struct Level {
    dims: [u32; 3],
    label: Buffer,
    bx: Buffer,
    by: Buffer,
    bz: Buffer,
    q: Buffer,
    rhs: Buffer,
}

#[derive(Clone, Copy)]
struct LRef<'a> {
    dims: [u32; 3],
    label: &'a Buffer,
    bx: &'a Buffer,
    by: &'a Buffer,
    bz: &'a Buffer,
    q: &'a Buffer,
    rhs: &'a Buffer,
}

struct Aux {
    partial: Buffer,
    scal: Buffer,
    /// max |velocity| after the gradient update (bits of an f32; reset by the divergence kernel)
    umax: Buffer,
    /// full indirect arguments of every gated multigrid dispatch (3 u32 per slot)
    gate_full: Buffer,
    /// the arguments in use: `gate_full`, or zeros once the early-out flag is set
    gate_args: Buffer,
    slots: u32,
}

pub struct Projection {
    gpu: Arc<Gpu>,
    ctx: Ctx,
    kind: ProjectionKind,
    dims: [u32; 3],
    levels: Vec<Level>,
    aux: Aux,
    neural: Option<Box<dyn NeuralPass>>,
    pub coarse_sweeps: u32,
    pub exact_iters: u32,
    pub exact_tol: f32,
    /// clamp of the projected velocity (0 = off), applied inside the gradient kernel
    pub max_velocity: f32,
    pub jacobi_omega: f32,
    /// factor on the prolongated coarse correction of `Multigrid` (1 = plain V-cycle). Default 0.9: the plain cycle
    /// over-corrects next to obstacles / open boundaries (a single undamped V(2,2) multiplied the worst-cell
    /// divergence of the plume scene by ~4 to 6, damped 0.9 reduces it to ~0.03; measured in NOTES.md)
    pub coarse_damp: f32,
    /// `Neural` only: finish with `(vcycles, pre, post)` multigrid cycles instead of `polish_sweeps` RBGS sweeps
    /// (the network as the V-cycle initial guess; the sweep count is then ignored)
    pub neural_mg: Option<(u32, u32, u32)>,
    /// opt-in speed / accuracy options (default = the plain solver), see `quality.rs`
    pub tuning: ProjectionTuning,
    qhist: Option<Buffer>,
    /// dispatches of the last `record`
    last: usize,
}

fn p3(d: [u32; 3]) -> Params {
    Params {
        d: [d[0], d[1], d[2], 0],
        ..Default::default()
    }
}
fn cells(d: [u32; 3]) -> u32 {
    d[0] * d[1] * d[2]
}

/// The multigrid hierarchy seen from the finest level (`q0`, `rhs0` its unknown and right-hand side), built on
/// demand: no allocation per solve.
struct Hier<'a> {
    fine: LRef<'a>,
    levels: &'a [Level],
}

impl<'a> Hier<'a> {
    fn len(&self) -> usize {
        self.levels.len() + 1
    }
    fn at(&self, l: usize) -> LRef<'a> {
        if l == 0 {
            return self.fine;
        }
        let v = &self.levels[l - 1];
        LRef {
            dims: v.dims,
            label: &v.label,
            bx: &v.bx,
            by: &v.by,
            bz: &v.bz,
            q: &v.q,
            rhs: &v.rhs,
        }
    }
}

fn refs<'a>(levels: &'a [Level], g: &'a MacBuffers, q0: &'a Buffer, rhs0: &'a Buffer) -> Hier<'a> {
    Hier {
        fine: LRef {
            dims: g.dims,
            label: &g.label,
            bx: &g.bx,
            by: &g.by,
            bz: &g.bz,
            q: q0,
            rhs: rhs0,
        },
        levels,
    }
}

/// (indirect-argument buffer, byte offset) of a gated dispatch (multigrid early-out).
type Gate<'a> = Option<(&'a Buffer, u64)>;

fn gdispatch<P: ComputeRecorder>(
    rec: &mut Rec<P>,
    k: &'static str,
    bufs: &[&Buffer],
    p: Params,
    groups: [u32; 3],
    gate: Gate,
) {
    match gate {
        Some((b, off)) => rec.dispatch_indirect(k, bufs, p, b, off),
        None => rec.dispatch(k, bufs, p, groups),
    }
}

fn rbgs<P: ComputeRecorder>(rec: &mut Rec<P>, l: &LRef, color: u32, gate: Gate) {
    let mut p = p3(l.dims);
    p.a[0] = color;
    gdispatch(
        rec,
        "rbgs",
        &[l.label, l.bx, l.by, l.bz, l.q, l.rhs],
        p,
        groups3([l.dims[0].div_ceil(2), l.dims[1], l.dims[2]]),
        gate,
    );
}

/// Labels and face coefficients of every coarse level. Dispatch k makes the coefficients of level k (k >= 1) and the
/// labels of level k + 1: both read only the labels of level k (`coarsen.wgsl`).
fn coarsen<P: ComputeRecorder>(rec: &mut Rec<P>, r: &Hier) {
    let len = r.len();
    if len < 2 {
        return;
    }
    for k in 0..len {
        let cur = r.at(k);
        let has_beta = k >= 1;
        let has_label = k + 1 < len;
        // what a disabled half binds: buffers of the hierarchy distinct from the enabled half's (never written)
        let fine = if has_beta { r.at(k - 1) } else { r.at(0) };
        let coarse_b = if has_beta { cur } else { r.at(1) };
        let next = if has_label { r.at(k + 1) } else { r.at(k - 1) };
        let nn = if has_label { next.dims } else { [0; 3] };
        let p = Params {
            d: [
                fine.dims[0],
                fine.dims[1],
                fine.dims[2],
                has_beta as u32 | (has_label as u32) << 1,
            ],
            a: [cur.dims[0], cur.dims[1], cur.dims[2], 0],
            g: [
                f32::from_bits(nn[0]),
                f32::from_bits(nn[1]),
                f32::from_bits(nn[2]),
                0.0,
            ],
            ..Default::default()
        };
        rec.dispatch(
            "coarsen",
            &[
                cur.label,
                fine.bx,
                fine.by,
                fine.bz,
                coarse_b.bx,
                coarse_b.by,
                coarse_b.bz,
                next.label,
            ],
            p,
            groups3([cur.dims[0] + 1, cur.dims[1] + 1, cur.dims[2] + 1]),
        );
    }
}

#[derive(Clone, Copy)]
struct CyCfg<'a> {
    pre: u32,
    post: u32,
    sweeps: u32,
    damp: f32,
    /// levels (counted from the finest) whose coarse problem is solved twice per cycle (W)
    w_levels: usize,
    /// early-out gate buffer (None = ungated)
    gate: Option<&'a Buffer>,
}

fn restrict<P: ComputeRecorder>(rec: &mut Rec<P>, r: &Hier, l: usize, gate: Gate) {
    let (f, c) = (&r.at(l), &r.at(l + 1));
    let mut p = p3(f.dims);
    p.a = [c.dims[0], c.dims[1], c.dims[2], 0];
    gdispatch(
        rec,
        "resid_restrict",
        &[f.label, f.bx, f.by, f.bz, f.q, f.rhs, c.rhs, c.q],
        p,
        groups3(c.dims),
        gate,
    );
}

fn prolong<P: ComputeRecorder>(rec: &mut Rec<P>, r: &Hier, l: usize, damp: f32, gate: Gate) {
    let (f, c) = (&r.at(l), &r.at(l + 1));
    let mut p = p3(f.dims);
    p.a = [c.dims[0], c.dims[1], c.dims[2], 0];
    p.f[0] = damp;
    gdispatch(
        rec,
        "prolong",
        &[f.label, f.bx, f.by, f.bz, f.q, c.label, c.q],
        p,
        groups3(f.dims),
        gate,
    );
}

/// One multigrid cycle starting at level `l` (V when `w_levels == 0`; the dispatch order of the V case is the
/// one the solver always had).
fn cycle<P: ComputeRecorder>(rec: &mut Rec<P>, r: &Hier, l: usize, c: &CyCfg) {
    let last = r.len() - 1;
    let g = |kind: usize| c.gate.map(|b| (b, ((3 * l + kind) * 12) as u64));
    if l == last {
        let cl = &r.at(last);
        let mut p = p3(cl.dims);
        p.a[0] = c.sweeps;
        gdispatch(
            rec,
            "coarse_solve",
            &[cl.label, cl.bx, cl.by, cl.bz, cl.q, cl.rhs],
            p,
            [1, 1, 1],
            g(0),
        );
        return;
    }
    for _ in 0..c.pre {
        rbgs(rec, &r.at(l), 0, g(0));
        rbgs(rec, &r.at(l), 1, g(0));
    }
    restrict(rec, r, l, g(1));
    let reps = if l < c.w_levels { 2 } else { 1 };
    for _ in 0..reps {
        cycle(rec, r, l + 1, c);
    }
    prolong(rec, r, l, c.damp, g(2));
    for _ in 0..c.post {
        rbgs(rec, &r.at(l), 1, g(0));
        rbgs(rec, &r.at(l), 0, g(0));
    }
}

/// Half-resolution solve: restrict the fine residual, `vcycles` cycles on level 1, prolong, `post` fine sweep pairs.
fn half_res_solve<P: ComputeRecorder>(rec: &mut Rec<P>, r: &Hier, h: HalfRes, c: &CyCfg) {
    restrict(rec, r, 0, None);
    for _ in 0..h.vcycles.max(1) {
        cycle(rec, r, 1, &CyCfg { gate: None, ..*c });
    }
    prolong(rec, r, 0, c.damp, None);
    for _ in 0..h.post {
        rbgs(rec, &r.at(0), 1, None);
        rbgs(rec, &r.at(0), 0, None);
    }
}

/// `cycles` cycles, each skipped (zero-size indirect dispatches) once the relative residual of `A q = D`
/// is below `tol`; the decision is made on the GPU, no readback.
fn gated_cycles<P: ComputeRecorder>(
    rec: &mut Rec<P>,
    g: &MacBuffers,
    r: &Hier,
    aux: &Aux,
    cycles: u32,
    tol: f32,
    c: &CyCfg,
) {
    let n = cells(g.dims);
    let nd = groups1(n)[0];
    let dp = Params {
        d: [n, 0, 0, 0],
        ..Default::default()
    };
    let sc = |op: u32| Params {
        a: [op, nd, 0, 0],
        f: [tol * tol, 0.0, 0.0, 0.0],
        ..Default::default()
    };
    rec.dispatch(
        "dot2",
        &[&g.d, &g.d, &g.d, &g.d, &aux.partial],
        dp,
        groups1(n),
    );
    rec.dispatch("scalar", &[&aux.partial, &aux.scal], sc(1), [1, 1, 1]);
    let gate = Some(&aux.gate_args);
    for _ in 0..cycles {
        rec.dispatch(
            "residual",
            &[&g.label, &g.bx, &g.by, &g.bz, &g.q, &g.d, &g.r],
            p3(g.dims),
            groups3(g.dims),
        );
        rec.dispatch(
            "dot2",
            &[&g.r, &g.r, &g.r, &g.r, &aux.partial],
            dp,
            groups1(n),
        );
        rec.dispatch("scalar", &[&aux.partial, &aux.scal], sc(2), [1, 1, 1]);
        rec.dispatch(
            "gate_args",
            &[&aux.gate_full, &aux.gate_args, &aux.scal],
            Params {
                d: [aux.slots * 3, 0, 0, 0],
                ..Default::default()
            },
            [(aux.slots * 3).div_ceil(64), 1, 1],
        );
        cycle(rec, r, 0, &CyCfg { gate, ..*c });
    }
}

fn mean_sub<P: ComputeRecorder>(rec: &mut Rec<P>, g: &MacBuffers, aux: &Aux, a: &Buffer) {
    let n = cells(g.dims);
    let gp = groups1(n)[0];
    rec.dispatch(
        "sum_reduce",
        &[&g.label, a, &aux.partial],
        Params {
            d: [n, 0, 0, 0],
            ..Default::default()
        },
        groups1(n),
    );
    rec.dispatch(
        "scalar",
        &[&aux.partial, &aux.scal],
        Params {
            a: [0, gp, 0, 0],
            ..Default::default()
        },
        [1, 1, 1],
    );
    rec.dispatch(
        "sub_mean",
        &[&g.label, a, &aux.scal],
        Params {
            d: [n, 0, 0, 0],
            ..Default::default()
        },
        groups1(n),
    );
}

fn jacobi<P: ComputeRecorder>(rec: &mut Rec<P>, g: &MacBuffers, iters: u32, omega: f32) {
    let mut p = p3(g.dims);
    p.f[0] = omega;
    let gr = groups3(g.dims);
    for it in 0..iters {
        let (a, b) = if it % 2 == 0 {
            (&g.q, &g.tmp)
        } else {
            (&g.tmp, &g.q)
        };
        rec.dispatch(
            "jacobi",
            &[&g.label, &g.bx, &g.by, &g.bz, a, b, &g.d],
            p,
            gr,
        );
    }
    if iters % 2 == 1 {
        rec.copy(&g.tmp, &g.q, cells(g.dims));
    }
}

fn pcg<P: ComputeRecorder>(
    rec: &mut Rec<P>,
    g: &MacBuffers,
    levels: &[Level],
    aux: &Aux,
    iters: u32,
    tol: f32,
    sweeps: u32,
) {
    let n = cells(g.dims);
    let nd = groups1(n)[0];
    let ga = groups3(g.dims);
    let na = ga[0] * ga[1] * ga[2];
    let dp = Params {
        d: [n, 0, 0, 0],
        ..Default::default()
    };
    let sc = |op: u32, count: u32| Params {
        a: [op, count, 0, 0],
        f: [tol * tol, 0.0, 0.0, 0.0],
        ..Default::default()
    };
    let rf = refs(levels, g, &g.z, &g.r);
    coarsen(rec, &rf);
    rec.dispatch(
        "dot2",
        &[&g.d, &g.d, &g.d, &g.d, &aux.partial],
        dp,
        groups1(n),
    );
    rec.dispatch("scalar", &[&aux.partial, &aux.scal], sc(1, nd), [1, 1, 1]);
    rec.dispatch(
        "residual",
        &[&g.label, &g.bx, &g.by, &g.bz, &g.q, &g.d, &g.r],
        p3(g.dims),
        ga,
    );
    rec.fill(&g.z, n, 0.0);
    cycle(
        rec,
        &rf,
        0,
        &CyCfg {
            pre: 2,
            post: 2,
            sweeps,
            damp: 1.0,
            w_levels: 0,
            gate: None,
        },
    );
    if g.singular {
        mean_sub(rec, g, aux, &g.z);
    }
    rec.copy(&g.z, &g.pd, n);
    rec.dispatch(
        "dot2",
        &[&g.r, &g.z, &g.r, &g.r, &aux.partial],
        dp,
        groups1(n),
    );
    rec.dispatch("scalar", &[&aux.partial, &aux.scal], sc(2, nd), [1, 1, 1]);
    for _ in 0..iters {
        rec.dispatch(
            "apply_dot",
            &[&g.label, &g.bx, &g.by, &g.bz, &g.pd, &g.ap, &aux.partial],
            p3(g.dims),
            ga,
        );
        rec.dispatch("scalar", &[&aux.partial, &aux.scal], sc(3, na), [1, 1, 1]);
        rec.dispatch(
            "cg_update",
            &[&g.q, &g.r, &g.pd, &g.ap, &aux.scal, &aux.partial],
            dp,
            groups1(n),
        );
        rec.dispatch("scalar", &[&aux.partial, &aux.scal], sc(4, nd), [1, 1, 1]);
        rec.copy(&g.z, &g.zold, n);
        rec.fill(&g.z, n, 0.0);
        cycle(
            rec,
            &rf,
            0,
            &CyCfg {
                pre: 2,
                post: 2,
                sweeps,
                damp: 1.0,
                w_levels: 0,
                gate: None,
            },
        );
        if g.singular {
            mean_sub(rec, g, aux, &g.z);
        }
        rec.dispatch(
            "dot2",
            &[&g.r, &g.z, &g.r, &g.zold, &aux.partial],
            dp,
            groups1(n),
        );
        rec.dispatch("scalar", &[&aux.partial, &aux.scal], sc(5, nd), [1, 1, 1]);
        rec.dispatch("cg_pupdate", &[&g.pd, &g.z, &aux.scal], dp, groups1(n));
    }
}

impl Projection {
    #[cfg(feature = "standalone")]
    pub fn new(gpu: &Arc<Gpu>, dims: [u32; 3], kind: ProjectionKind) -> Self {
        Self::with_pipes(gpu, &Pipes::shared(gpu), dims, kind)
    }
    pub fn with_pipes(
        gpu: &Arc<Gpu>,
        pipes: &Arc<Pipes>,
        dims: [u32; 3],
        kind: ProjectionKind,
    ) -> Self {
        let mut levels = Vec::new();
        let mut cur = dims;
        while cur.iter().copied().max().unwrap() > 8 {
            cur = [cur[0].div_ceil(2), cur[1].div_ceil(2), cur[2].div_ceil(2)];
            let n = cells(cur) as u64;
            let fc = face_counts(cur);
            levels.push(Level {
                dims: cur,
                label: gpu.storage("mg label", n * 4),
                bx: gpu.storage("mg bx", fc[0] as u64 * 4),
                by: gpu.storage("mg by", fc[1] as u64 * 4),
                bz: gpu.storage("mg bz", fc[2] as u64 * 4),
                q: gpu.storage("mg q", n * 4),
                rhs: gpu.storage("mg rhs", n * 4),
            });
        }
        let n = cells(dims) as u64;
        let slots = 3 * levels.len() as u32 + 1;
        let mut full: Vec<u32> = Vec::new();
        let mut dd = dims;
        for level in &levels {
            let c: [u32; 3] = level.dims;
            full.extend(groups3([dd[0].div_ceil(2), dd[1], dd[2]]));
            full.extend(groups3(c));
            full.extend(groups3(dd));
            dd = c;
        }
        full.extend([1u32, 1, 1]);
        let gate_full = gpu.storage("gate full", full.len() as u64 * 4);
        gpu.upload(&gate_full, &full);
        let gate_args = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("gate args"),
            size: (full.len() as u64 * 4).max(16),
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::INDIRECT
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        gpu.upload(&gate_args, &full);
        let aux = Aux {
            partial: gpu.storage("partials", 2 * (n / 32 + 4096) * 4),
            scal: gpu.storage("scalars", 64),
            umax: gpu.storage("max speed", 4),
            gate_full,
            gate_args,
            slots,
        };
        Projection {
            gpu: gpu.clone(),
            ctx: Ctx::new(gpu, pipes),
            kind,
            dims,
            levels,
            aux,
            neural: None,
            coarse_sweeps: 32,
            exact_iters: 30,
            exact_tol: 1e-6,
            max_velocity: 0.0,
            jacobi_omega: 0.8,
            coarse_damp: 0.9,
            neural_mg: None,
            tuning: ProjectionTuning::default(),
            qhist: None,
            last: 0,
        }
    }
    pub fn kind(&self) -> ProjectionKind {
        self.kind
    }
    pub fn set_kind(&mut self, k: ProjectionKind) {
        self.kind = k;
    }
    pub fn set_neural_pass(&mut self, p: Option<Box<dyn NeuralPass>>) {
        self.neural = p;
    }
    #[cfg(feature = "standalone")]
    /// Install the GPU network `net` (built for this projection's dimensions) as the neural pass.
    pub fn install_neural(
        &mut self,
        net: &nf_neural::net::Net,
    ) -> Result<(), crate::neural::NeuralError> {
        let p = crate::neural::GpuNet::new(&self.gpu, net, self.dims)?;
        self.neural = Some(Box::new(p));
        Ok(())
    }
    #[cfg(feature = "standalone")]
    /// Install the embedded budget network (`nf_neural/weights/pressure.nfw`).
    pub fn install_embedded_neural(&mut self) {
        self.neural = Some(Box::new(crate::neural::GpuNet::embedded(
            &self.gpu, self.dims,
        )));
    }
    #[cfg(feature = "standalone")]
    /// Install a network from a `.nfw` file.
    pub fn install_neural_file(&mut self, path: &std::path::Path) -> Result<(), String> {
        self.neural = Some(Box::new(crate::neural::GpuNet::from_path(
            &self.gpu, path, self.dims,
        )?));
        Ok(())
    }
    /// One word: the bits of max |velocity| over every face after the last recorded gradient update (the gradient
    /// kernel reduces the values it writes; a non-negative `f32`'s bits order like the value).
    pub fn max_speed_buffer(&self) -> &Buffer {
        &self.aux.umax
    }
    pub fn level_count(&self) -> usize {
        self.levels.len() + 1
    }
    /// Dispatches recorded by the last encode call (pass count for NOTES).
    pub fn last_dispatches(&self) -> usize {
        self.last
    }
    /// Start a new submission: the parameters of what was recorded before are no longer needed. See
    /// [`Projection::record`].
    pub fn begin_submit(&mut self) {
        self.ctx.reset();
    }

    fn warm_in<P: ComputeRecorder>(
        rec: &mut Rec<P>,
        g: &MacBuffers,
        w: WarmStart,
        qh: Option<&Buffer>,
    ) {
        let n = cells(g.dims);
        match w {
            WarmStart::Previous => {}
            WarmStart::Zero => rec.fill(&g.q, n, 0.0),
            WarmStart::Scaled(f) => rec.dispatch(
                "scale_buf",
                &[&g.q],
                Params {
                    d: [n, 0, 0, 0],
                    f: [f, 0.0, 0.0, 0.0],
                    ..Default::default()
                },
                groups1(n),
            ),
            WarmStart::Extrapolated(t) => {
                if let Some(qh) = qh {
                    rec.dispatch(
                        "extrap",
                        &[&g.q, qh],
                        Params {
                            d: [n, 0, 0, 0],
                            f: [t, 0.0, 0.0, 0.0],
                            ..Default::default()
                        },
                        groups1(n),
                    );
                }
            }
        }
    }
    /// Install the opt-in tuning (allocates the pressure history the extrapolating warm start needs).
    pub fn set_tuning(&mut self, t: ProjectionTuning) {
        if matches!(t.warm_start, WarmStart::Extrapolated(_)) && self.qhist.is_none() {
            let n = cells(self.dims) as u64;
            let b = self.gpu.storage("q history", n * 4);
            self.gpu.upload(&b, &vec![0.0f32; n as usize]);
            self.qhist = Some(b);
        }
        self.tuning = t;
    }

    fn divergence_in<P: ComputeRecorder>(rec: &mut Rec<P>, g: &MacBuffers, aux: &Aux) {
        rec.dispatch(
            "divergence",
            &[&g.label, &g.u, &g.v, &g.w, &g.q, &g.d, &aux.umax],
            p3(g.dims),
            groups3(g.dims),
        );
        if g.singular {
            mean_sub(rec, g, aux, &g.d);
        }
    }
    fn gradient_in<P: ComputeRecorder>(rec: &mut Rec<P>, g: &MacBuffers, aux: &Aux, vmax: f32) {
        let mut p = p3(g.dims);
        p.f[0] = vmax;
        rec.dispatch(
            "grad",
            &[&g.bx, &g.by, &g.bz, &g.q, &g.u, &g.v, &g.w, &aux.umax],
            p,
            groups3([g.dims[0] + 1, g.dims[1] + 1, g.dims[2] + 1]),
        );
    }
    fn solve_in<P: ComputeRecorder>(
        rec: &mut Rec<P>,
        g: &MacBuffers,
        kind: ProjectionKind,
        levels: &[Level],
        aux: &Aux,
        cfg: Cfg,
    ) {
        match kind {
            ProjectionKind::Jacobi { iters } => jacobi(rec, g, iters, cfg.omega),
            ProjectionKind::Rbgs { iters } => {
                let r = refs(&[], g, &g.q, &g.d);
                for _ in 0..iters {
                    rbgs(rec, &r.at(0), 0, None);
                    rbgs(rec, &r.at(0), 1, None);
                }
            }
            ProjectionKind::Multigrid { vcycles, pre, post } => {
                let r = refs(levels, g, &g.q, &g.d);
                coarsen(rec, &r);
                let w_levels = match cfg.cycle {
                    CycleKind::V => 0,
                    CycleKind::W { levels } => levels as usize,
                };
                let c = CyCfg {
                    pre,
                    post,
                    sweeps: cfg.coarse_sweeps,
                    damp: cfg.damp,
                    w_levels,
                    gate: None,
                };
                if let (Some(h), true) = (cfg.half_res, r.len() > 1) {
                    half_res_solve(rec, &r, h, &c);
                } else if let (Some(tol), true) = (cfg.early_out, r.len() > 1) {
                    gated_cycles(rec, g, &r, aux, vcycles, tol, &c);
                } else {
                    for _ in 0..vcycles {
                        cycle(rec, &r, 0, &c);
                    }
                }
            }
            ProjectionKind::Exact => pcg(rec, g, levels, aux, cfg.exact_iters, cfg.exact_tol, 64),
            ProjectionKind::Neural { .. } if cfg.neural_mg.is_some() => {
                let (vc, pre, post) = cfg.neural_mg.unwrap();
                let r = refs(levels, g, &g.q, &g.d);
                coarsen(rec, &r);
                for _ in 0..vc {
                    cycle(
                        rec,
                        &r,
                        0,
                        &CyCfg {
                            pre,
                            post,
                            sweeps: cfg.coarse_sweeps,
                            damp: cfg.damp,
                            w_levels: 0,
                            gate: None,
                        },
                    );
                }
            }
            ProjectionKind::Neural { polish_sweeps } => {
                let r = refs(&[], g, &g.q, &g.d);
                for _ in 0..polish_sweeps {
                    rbgs(rec, &r.at(0), 0, None);
                    rbgs(rec, &r.at(0), 1, None);
                }
            }
        }
        if g.singular {
            mean_sub(rec, g, aux, &g.q);
        }
    }

    /// Divergence kernel only (D into `g.d`, `q` masked). One call per queue submit.
    pub fn encode_divergence<E: Encoder + ?Sized>(&mut self, enc: &mut E, g: &MacBuffers) {
        self.ctx.reset();
        {
            let mut rec = Rec::new(&mut self.ctx, enc);
            Self::divergence_in(&mut rec, g, &self.aux);
        }
        self.ctx.flush();
    }
    /// The solver iterations only (no divergence, no gradient), warm start from `g.q`. One call per submit.
    /// For `Neural` this runs the polish sweeps only.
    pub fn encode_solve<E: Encoder + ?Sized>(&mut self, enc: &mut E, g: &MacBuffers) {
        self.ctx.reset();
        let cfg = self.cfg();
        {
            let mut rec = Rec::new(&mut self.ctx, enc);
            Self::solve_in(&mut rec, g, self.kind, &self.levels, &self.aux, cfg);
        }
        self.ctx.flush();
    }
    /// Like `encode_solve`, but for `Neural` first runs the installed network pass (reads `g.d`, `g.q`), so a case
    /// with a given `D` (a dump) can be solved without a velocity field. Returns `NeuralUnavailable` without a pass.
    pub fn encode_neural_solve(
        &mut self,
        enc: &mut wgpu::CommandEncoder,
        g: &MacBuffers,
    ) -> Result<(), ProjectionError> {
        let neural = matches!(self.kind, ProjectionKind::Neural { .. });
        if neural && self.neural.is_none() {
            return Err(ProjectionError::NeuralUnavailable);
        }
        if neural {
            self.neural.as_mut().unwrap().encode(enc, g);
        }
        self.encode_solve(enc, g);
        Ok(())
    }
    /// Gradient subtraction only.
    pub fn encode_gradient<E: Encoder + ?Sized>(&mut self, enc: &mut E, g: &MacBuffers) {
        self.ctx.reset();
        {
            let mut rec = Rec::new(&mut self.ctx, enc);
            Self::gradient_in(&mut rec, g, &self.aux, self.max_velocity);
        }
        self.ctx.flush();
    }

    /// Divergence, solve, gradient subtract, recorded into `enc` as the only projection of its submission (no
    /// readback). Several projections in one submission: [`Projection::begin_submit`] once, then
    /// [`Projection::record`] each.
    pub fn encode<E: Encoder + ?Sized>(
        &mut self,
        enc: &mut E,
        g: &MacBuffers,
    ) -> Result<(), ProjectionError> {
        self.ctx.reset();
        self.record(enc, g)
    }

    /// Divergence, solve, gradient subtract, recorded into `enc` after whatever this projection recorded since
    /// [`Projection::begin_submit`] (each record keeps its own parameters until that submission is done).
    pub fn record<E: Encoder + ?Sized>(
        &mut self,
        enc: &mut E,
        g: &MacBuffers,
    ) -> Result<(), ProjectionError> {
        let neural = matches!(self.kind, ProjectionKind::Neural { .. });
        if neural && self.neural.is_none() {
            return Err(ProjectionError::NeuralUnavailable);
        }
        let before = self.ctx.dispatches;
        let cfg = self.cfg();
        {
            let mut rec = Rec::new(&mut self.ctx, enc);
            Self::divergence_in(&mut rec, g, &self.aux);
            Self::warm_in(&mut rec, g, self.tuning.warm_start, self.qhist.as_ref());
            if !neural {
                Self::solve_in(&mut rec, g, self.kind, &self.levels, &self.aux, cfg);
                Self::gradient_in(&mut rec, g, &self.aux, self.max_velocity);
            }
        }
        if neural {
            // the learned pass records its own passes on a plain wgpu encoder
            let Some(raw) = enc.wgpu_encoder() else {
                return Err(ProjectionError::NeuralUnavailable);
            };
            self.neural.as_mut().unwrap().encode(raw, g);
            let mut rec = Rec::new(&mut self.ctx, enc);
            Self::solve_in(&mut rec, g, self.kind, &self.levels, &self.aux, cfg);
            Self::gradient_in(&mut rec, g, &self.aux, self.max_velocity);
        }
        self.ctx.flush();
        self.last = self.ctx.dispatches - before;
        Ok(())
    }

    /// Blocking CPU check of the current buffers: `max|D|`, `max|A q - D|` and the divergence of the current
    /// velocity (after `encode` + submit this is the divergence after projection). For tests.
    #[cfg(feature = "standalone")]
    pub fn residual(&self, g: &MacBuffers) -> ProjectionStats {
        let gp = &self.gpu;
        let n = g.n_cells();
        let fc = g.face_counts();
        let lab: Vec<u32> = gp.read(&g.label, n);
        let (bx, by, bz): (Vec<f32>, Vec<f32>, Vec<f32>) = (
            gp.read(&g.bx, fc[0]),
            gp.read(&g.by, fc[1]),
            gp.read(&g.bz, fc[2]),
        );
        let (u, v, w): (Vec<f32>, Vec<f32>, Vec<f32>) = (
            gp.read(&g.u, fc[0]),
            gp.read(&g.v, fc[1]),
            gp.read(&g.w, fc[2]),
        );
        let q: Vec<f32> = gp.read(&g.q, n);
        let d: Vec<f32> = gp.read(&g.d, n);
        cpu_stats(g.dims, &lab, [&bx, &by, &bz], [&u, &v, &w], &q, &d)
    }
    pub fn dims(&self) -> [u32; 3] {
        self.dims
    }
}

/// CPU evaluation of `A q - D` and of the divergence of a velocity field (reference implementation used by
/// `residual` and by the tests; independent of every kernel).
pub fn cpu_stats(
    dims: [u32; 3],
    lab: &[u32],
    b: [&[f32]; 3],
    uvw: [&[f32]; 3],
    q: &[f32],
    d: &[f32],
) -> ProjectionStats {
    let (nx, ny, nz) = (dims[0] as usize, dims[1] as usize, dims[2] as usize);
    let mut s = ProjectionStats::default();
    for z in 0..nz {
        for y in 0..ny {
            for x in 0..nx {
                let i = x + nx * (y + ny * z);
                if lab[i] != FLUID {
                    continue;
                }
                let fx = x + (nx + 1) * (y + ny * z);
                let fy = x + nx * (y + (ny + 1) * z);
                let fz = i;
                let faces = [
                    (b[0][fx], if x > 0 { Some(i - 1) } else { None }),
                    (b[0][fx + 1], if x + 1 < nx { Some(i + 1) } else { None }),
                    (b[1][fy], if y > 0 { Some(i - nx) } else { None }),
                    (b[1][fy + nx], if y + 1 < ny { Some(i + nx) } else { None }),
                    (b[2][fz], if z > 0 { Some(i - nx * ny) } else { None }),
                    (
                        b[2][fz + nx * ny],
                        if z + 1 < nz { Some(i + nx * ny) } else { None },
                    ),
                ];
                let mut aq = 0.0f64;
                for (beta, nb) in faces {
                    if beta > 0.0 {
                        let qn = nb
                            .map(|j| if lab[j] == FLUID { q[j] } else { 0.0 })
                            .unwrap_or(0.0);
                        aq += beta as f64 * (q[i] as f64 - qn as f64);
                    }
                }
                let res = aq - d[i] as f64;
                let div = (uvw[0][fx + 1] - uvw[0][fx]) as f64
                    + (uvw[1][fy + nx] - uvw[1][fy]) as f64
                    + (uvw[2][fz + nx * ny] - uvw[2][fz]) as f64;
                s.max_d = s.max_d.max(d[i].abs());
                s.max_residual = s.max_residual.max(res.abs() as f32);
                s.max_div_after = s.max_div_after.max(div.abs() as f32);
                s.l2_d += (d[i] as f64).powi(2);
                s.l2_residual += res * res;
            }
        }
    }
    s.l2_d = s.l2_d.sqrt();
    s.l2_residual = s.l2_residual.sqrt();
    s
}

#[cfg(feature = "standalone")]
/// Write one projection case in the `NFPC` format of DESIGN.md (`q_prev` / `q_ref` default to zeros / NaN).
// A real path from a headless tool, never a project file (Pulsar: architecture/std-fs-allowed.txt).
#[expect(clippy::disallowed_methods)]
pub fn dump_case(
    gpu: &Gpu,
    g: &MacBuffers,
    path: &std::path::Path,
    q_prev: Option<&[f32]>,
    q_ref: Option<&[f32]>,
) -> std::io::Result<()> {
    let n = g.n_cells();
    let fc = g.face_counts();
    let mut out: Vec<u8> = Vec::new();
    out.extend_from_slice(b"NFPC");
    for v in [1u32, g.dims[0], g.dims[1], g.dims[2]] {
        out.extend_from_slice(&v.to_le_bytes());
    }
    let lab: Vec<u32> = gpu.read(&g.label, n);
    out.extend_from_slice(bytemuck::cast_slice(&lab));
    for (b, c) in [(&g.bx, fc[0]), (&g.by, fc[1]), (&g.bz, fc[2])] {
        let v: Vec<f32> = gpu.read(b, c);
        out.extend_from_slice(bytemuck::cast_slice(&v));
    }
    let d: Vec<f32> = gpu.read(&g.d, n);
    out.extend_from_slice(bytemuck::cast_slice(&d));
    let zeros = vec![0.0f32; n];
    out.extend_from_slice(bytemuck::cast_slice(q_prev.unwrap_or(&zeros)));
    let nan = vec![f32::NAN; n];
    out.extend_from_slice(bytemuck::cast_slice(q_ref.unwrap_or(&nan)));
    std::fs::write(path, out)
}

#[derive(Clone, Copy)]
struct Cfg {
    neural_mg: Option<(u32, u32, u32)>,
    omega: f32,
    damp: f32,
    coarse_sweeps: u32,
    exact_iters: u32,
    exact_tol: f32,
    early_out: Option<f32>,
    cycle: CycleKind,
    half_res: Option<HalfRes>,
}
impl Projection {
    fn cfg(&self) -> Cfg {
        let t = &self.tuning;
        Cfg {
            neural_mg: self.neural_mg,
            damp: self.coarse_damp,
            omega: self.jacobi_omega,
            coarse_sweeps: self.coarse_sweeps,
            exact_iters: self.exact_iters,
            exact_tol: self.exact_tol,
            early_out: t.early_out,
            cycle: t.cycle,
            half_res: t.half_res,
        }
    }
}
