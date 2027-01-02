//! The variable-coefficient Poisson operator of DESIGN.md, smoothers, a multigrid V-cycle, and
//! preconditioned CG.
//!
//! Internally an operator level stores the operator in conductance form:
//! `(A q)_c = ground_c q_c + sum_f c_f (q_c - q_nb)` over FLUID cells, where `ground_c` is the sum of
//! the coefficients of faces towards AIR cells or towards the outside of the domain (an open border:
//! the outside counts as AIR, `q = 0`), and `c_f` the coefficient of FLUID-FLUID faces. This is exactly
//! the stencil of DESIGN.md (faces with `beta == 0` and faces towards SOLID cells carry nothing).
use crate::case::{ui, vi, wi, Case, AIR, FLUID};
use rayon::prelude::*;

const PAR_MIN: usize = 1 << 16;

#[derive(Clone)]
pub struct Level {
    pub dims: [usize; 3],
    pub active: Vec<u8>,
    pub ground: Vec<f32>,
    pub diag: Vec<f32>,
    pub cx: Vec<f32>,
    pub cy: Vec<f32>,
    pub cz: Vec<f32>,
}

struct SPtr(*mut f32);
// SAFETY: used only by `rbgs_color`, whose threads each write the cells of their
// own z plane and one colour, and read only cells of the other colour.
unsafe impl Send for SPtr {}
// SAFETY: as for `Send`.
unsafe impl Sync for SPtr {}

fn series3(a: f32, b: f32, c: f32) -> f32 {
    if a > 0.0 && b > 0.0 && c > 0.0 {
        1.0 / (0.5 / a + 1.0 / b + 0.5 / c)
    } else {
        0.0
    }
}

impl Level {
    pub fn n(&self) -> usize {
        self.dims[0] * self.dims[1] * self.dims[2]
    }

    pub fn from_case(c: &Case) -> Level {
        let d = c.dims;
        let [nx, ny, nz] = d;
        let n = nx * ny * nz;
        let mut l = Level {
            dims: d,
            active: c.label.iter().map(|&v| (v == FLUID) as u8).collect(),
            ground: vec![0.0; n],
            diag: vec![0.0; n],
            cx: vec![0.0; (nx + 1) * ny * nz],
            cy: vec![0.0; nx * (ny + 1) * nz],
            cz: vec![0.0; nx * ny * (nz + 1)],
        };
        for z in 0..nz {
            for y in 0..ny {
                for x in 0..nx {
                    let i = x + nx * (y + ny * z);
                    if c.label[i] != FLUID {
                        continue;
                    }
                    let mut g = 0.0f32;
                    // (face coefficient, neighbour cell index or None for outside, slot, axis)
                    let nbs: [(f32, Option<usize>, usize, u8); 6] = [
                        (
                            c.bx[ui(d, x, y, z)],
                            (x > 0).then(|| i - 1),
                            ui(d, x, y, z),
                            0,
                        ),
                        (
                            c.bx[ui(d, x + 1, y, z)],
                            (x + 1 < nx).then(|| i + 1),
                            ui(d, x + 1, y, z),
                            0,
                        ),
                        (
                            c.by[vi(d, x, y, z)],
                            (y > 0).then(|| i - nx),
                            vi(d, x, y, z),
                            1,
                        ),
                        (
                            c.by[vi(d, x, y + 1, z)],
                            (y + 1 < ny).then(|| i + nx),
                            vi(d, x, y + 1, z),
                            1,
                        ),
                        (
                            c.bz[wi(d, x, y, z)],
                            (z > 0).then(|| i - nx * ny),
                            wi(d, x, y, z),
                            2,
                        ),
                        (
                            c.bz[wi(d, x, y, z + 1)],
                            (z + 1 < nz).then(|| i + nx * ny),
                            wi(d, x, y, z + 1),
                            2,
                        ),
                    ];
                    for (b, nb, slot, axis) in nbs {
                        if b <= 0.0 {
                            continue;
                        }
                        match nb {
                            None => g += b,
                            Some(j) => match c.label[j] {
                                AIR => g += b,
                                FLUID => match axis {
                                    0 => l.cx[slot] = b,
                                    1 => l.cy[slot] = b,
                                    _ => l.cz[slot] = b,
                                },
                                _ => {}
                            },
                        }
                    }
                    l.ground[i] = g;
                }
            }
        }
        l.finish_diag();
        l
    }

    fn finish_diag(&mut self) {
        let d = self.dims;
        let [nx, ny, nz] = d;
        for z in 0..nz {
            for y in 0..ny {
                for x in 0..nx {
                    let i = x + nx * (y + ny * z);
                    if self.active[i] == 0 {
                        self.diag[i] = 0.0;
                        continue;
                    }
                    self.diag[i] = self.ground[i]
                        + self.cx[ui(d, x, y, z)]
                        + self.cx[ui(d, x + 1, y, z)]
                        + self.cy[vi(d, x, y, z)]
                        + self.cy[vi(d, x, y + 1, z)]
                        + self.cz[wi(d, x, y, z)]
                        + self.cz[wi(d, x, y, z + 1)];
                }
            }
        }
    }

    /// Off-diagonal sum `sum_f c_f q_nb` at cell (x,y,z).
    #[inline(always)]
    fn offsum(&self, q: impl Fn(usize) -> f32, x: usize, y: usize, z: usize) -> f32 {
        let d = self.dims;
        let [nx, ny, nz] = d;
        let i = x + nx * (y + ny * z);
        let mut s = 0.0;
        if x > 0 {
            s += self.cx[ui(d, x, y, z)] * q(i - 1);
        }
        if x + 1 < nx {
            s += self.cx[ui(d, x + 1, y, z)] * q(i + 1);
        }
        if y > 0 {
            s += self.cy[vi(d, x, y, z)] * q(i - nx);
        }
        if y + 1 < ny {
            s += self.cy[vi(d, x, y + 1, z)] * q(i + nx);
        }
        if z > 0 {
            s += self.cz[wi(d, x, y, z)] * q(i - nx * ny);
        }
        if z + 1 < nz {
            s += self.cz[wi(d, x, y, z + 1)] * q(i + nx * ny);
        }
        s
    }

    /// `out = A q` (zero on non-FLUID cells).
    pub fn apply(&self, q: &[f32], out: &mut [f32]) {
        let [nx, ny, _nz] = self.dims;
        let plane = nx * ny;
        let f = |z: usize, o: &mut [f32]| {
            for y in 0..ny {
                for x in 0..nx {
                    let i = x + nx * (y + ny * z);
                    o[x + nx * y] = if self.active[i] == 0 {
                        0.0
                    } else {
                        self.diag[i] * q[i] - self.offsum(|j| q[j], x, y, z)
                    };
                }
            }
        };
        if self.n() >= PAR_MIN {
            out.par_chunks_mut(plane)
                .enumerate()
                .for_each(|(z, o)| f(z, o));
        } else {
            out.chunks_mut(plane).enumerate().for_each(|(z, o)| f(z, o));
        }
    }

    /// `out = A q` in f64 (reference arithmetic for the CG).
    pub fn apply64(&self, q: &[f64], out: &mut [f64]) {
        let d = self.dims;
        let [nx, ny, nz] = d;
        for z in 0..nz {
            for y in 0..ny {
                for x in 0..nx {
                    let i = x + nx * (y + ny * z);
                    if self.active[i] == 0 {
                        out[i] = 0.0;
                        continue;
                    }
                    let mut s = self.ground[i] as f64 * q[i];
                    if x > 0 {
                        s += self.cx[ui(d, x, y, z)] as f64 * (q[i] - q[i - 1]);
                    }
                    if x + 1 < nx {
                        s += self.cx[ui(d, x + 1, y, z)] as f64 * (q[i] - q[i + 1]);
                    }
                    if y > 0 {
                        s += self.cy[vi(d, x, y, z)] as f64 * (q[i] - q[i - nx]);
                    }
                    if y + 1 < ny {
                        s += self.cy[vi(d, x, y + 1, z)] as f64 * (q[i] - q[i + nx]);
                    }
                    if z > 0 {
                        s += self.cz[wi(d, x, y, z)] as f64 * (q[i] - q[i - nx * ny]);
                    }
                    if z + 1 < nz {
                        s += self.cz[wi(d, x, y, z + 1)] as f64 * (q[i] - q[i + nx * ny]);
                    }
                    out[i] = s;
                }
            }
        }
    }

    /// `out = rhs - A q` (zero on non-FLUID cells).
    pub fn residual(&self, q: &[f32], rhs: &[f32], out: &mut [f32]) {
        self.apply(q, out);
        for i in 0..out.len() {
            out[i] = if self.active[i] != 0 {
                rhs[i] - out[i]
            } else {
                0.0
            };
        }
    }

    /// One weighted Jacobi sweep `q += w D^-1 (rhs - A q)`.
    pub fn jacobi(&self, q: &mut [f32], rhs: &[f32], w: f32, scratch: &mut Vec<f32>) {
        scratch.resize(q.len(), 0.0);
        self.apply(q, scratch);
        for i in 0..q.len() {
            if self.active[i] != 0 && self.diag[i] > 0.0 {
                q[i] += w * (rhs[i] - scratch[i]) / self.diag[i];
            }
        }
    }

    /// Gauss-Seidel update of every cell of one colour (`(x+y+z) % 2 == color`), in place.
    pub fn rbgs_color(&self, q: &mut [f32], rhs: &[f32], color: usize) {
        let [nx, ny, nz] = self.dims;
        let p = SPtr(q.as_mut_ptr());
        let body = |z: usize| {
            // Reads neighbours (other colour, never written in this phase), writes own colour only.
            let pp = &p;
            // No slice over the buffer: other threads write it meanwhile.
            // SAFETY: `offsum` asks only for neighbours of a cell of this colour
            // inside the grid, which have the other colour: in bounds, and no
            // thread writes them in this phase.
            let q = |j: usize| unsafe { *pp.0.add(j) };
            for y in 0..ny {
                let mut x = (color + y + z) & 1;
                while x < nx {
                    let i = x + nx * (y + ny * z);
                    if self.active[i] != 0 && self.diag[i] > 0.0 {
                        let v = (rhs[i] + self.offsum(q, x, y, z)) / self.diag[i];
                        // SAFETY: `i` is in the grid, and only this thread
                        // touches a cell of this colour in plane `z`.
                        unsafe { *pp.0.add(i) = v };
                    }
                    x += 2;
                }
            }
        };
        if self.n() >= PAR_MIN {
            (0..nz).into_par_iter().for_each(body);
        } else {
            (0..nz).for_each(body);
        }
    }

    /// Adjoint of [`Level::rbgs_color`] with respect to `q`: given `g = dL/dq'`, overwrites it with `dL/dq`.
    pub fn rbgs_color_adjoint(&self, g: &mut [f32], color: usize) {
        let [nx, ny, nz] = self.dims;
        let d = self.dims;
        let t: Vec<f32> = (0..g.len())
            .map(|i| {
                let x = i % nx;
                let y = (i / nx) % ny;
                let z = i / (nx * ny);
                if (x + y + z) & 1 == color && self.active[i] != 0 && self.diag[i] > 0.0 {
                    g[i] / self.diag[i]
                } else {
                    0.0
                }
            })
            .collect();
        for z in 0..nz {
            for y in 0..ny {
                for x in 0..nx {
                    let i = x + nx * (y + ny * z);
                    if (x + y + z) & 1 == color && self.active[i] != 0 && self.diag[i] > 0.0 {
                        g[i] = 0.0;
                    } else {
                        let mut s = 0.0;
                        if x > 0 {
                            s += self.cx[ui(d, x, y, z)] * t[i - 1];
                        }
                        if x + 1 < nx {
                            s += self.cx[ui(d, x + 1, y, z)] * t[i + 1];
                        }
                        if y > 0 {
                            s += self.cy[vi(d, x, y, z)] * t[i - nx];
                        }
                        if y + 1 < ny {
                            s += self.cy[vi(d, x, y + 1, z)] * t[i + nx];
                        }
                        if z > 0 {
                            s += self.cz[wi(d, x, y, z)] * t[i - nx * ny];
                        }
                        if z + 1 < nz {
                            s += self.cz[wi(d, x, y, z + 1)] * t[i + nx * ny];
                        }
                        g[i] += s;
                    }
                }
            }
        }
    }

    /// `k` full red-black sweeps (red then black each).
    pub fn rbgs(&self, q: &mut [f32], rhs: &[f32], sweeps: usize) {
        for _ in 0..sweeps {
            self.rbgs_color(q, rhs, 0);
            self.rbgs_color(q, rhs, 1);
        }
    }

    /// Coarsen by 2 in every dimension (dims must be even). Face coefficients follow the physical
    /// rediscretisation: parallel sum of the four series paths per coarse face (half weight on the two
    /// faces inside the coarse cells); ground is the children's sum halved (twice the distance to a
    /// Dirichlet cell, four times the area).
    pub fn coarsen(&self) -> Level {
        let d = self.dims;
        let [nx, ny, nz] = d;
        let dc = [nx / 2, ny / 2, nz / 2];
        let [mx, my, mz] = dc;
        let nc = mx * my * mz;
        let mut l = Level {
            dims: dc,
            active: vec![0; nc],
            ground: vec![0.0; nc],
            diag: vec![0.0; nc],
            cx: vec![0.0; (mx + 1) * my * mz],
            cy: vec![0.0; mx * (my + 1) * mz],
            cz: vec![0.0; mx * my * (mz + 1)],
        };
        for z in 0..nz {
            for y in 0..ny {
                for x in 0..nx {
                    let i = x + nx * (y + ny * z);
                    let ci = (x / 2) + mx * ((y / 2) + my * (z / 2));
                    l.active[ci] |= self.active[i];
                    l.ground[ci] += 0.5 * self.ground[i];
                }
            }
        }
        for cz in 0..mz {
            for cy in 0..my {
                for cx in 0..mx {
                    for a in 0..2 {
                        for b in 0..2 {
                            if cx >= 1 {
                                let (y, z) = (2 * cy + a, 2 * cz + b);
                                l.cx[ui(dc, cx, cy, cz)] += series3(
                                    self.cx[ui(d, 2 * cx - 1, y, z)],
                                    self.cx[ui(d, 2 * cx, y, z)],
                                    self.cx[ui(d, 2 * cx + 1, y, z)],
                                );
                            }
                            if cy >= 1 {
                                let (x, z) = (2 * cx + a, 2 * cz + b);
                                l.cy[vi(dc, cx, cy, cz)] += series3(
                                    self.cy[vi(d, x, 2 * cy - 1, z)],
                                    self.cy[vi(d, x, 2 * cy, z)],
                                    self.cy[vi(d, x, 2 * cy + 1, z)],
                                );
                            }
                            if cz >= 1 {
                                let (x, y) = (2 * cx + a, 2 * cy + b);
                                l.cz[wi(dc, cx, cy, cz)] += series3(
                                    self.cz[wi(d, x, y, 2 * cz - 1)],
                                    self.cz[wi(d, x, y, 2 * cz)],
                                    self.cz[wi(d, x, y, 2 * cz + 1)],
                                );
                            }
                        }
                    }
                }
            }
        }
        l.finish_diag();
        l
    }

    fn restrict_sum(&self, fine: &[f32], coarse_dims: [usize; 3]) -> Vec<f32> {
        let [nx, ny, nz] = self.dims;
        let [mx, my, _] = coarse_dims;
        let mut out = vec![0.0; coarse_dims.iter().product()];
        for z in 0..nz {
            for y in 0..ny {
                for x in 0..nx {
                    out[(x / 2) + mx * ((y / 2) + my * (z / 2))] += fine[x + nx * (y + ny * z)];
                }
            }
        }
        out
    }

    fn prolong_add(&self, coarse: &[f32], coarse_dims: [usize; 3], fine: &mut [f32]) {
        let [nx, ny, nz] = self.dims;
        let [mx, my, _] = coarse_dims;
        for z in 0..nz {
            for y in 0..ny {
                for x in 0..nx {
                    let i = x + nx * (y + ny * z);
                    if self.active[i] != 0 {
                        fine[i] += coarse[(x / 2) + mx * ((y / 2) + my * (z / 2))];
                    }
                }
            }
        }
    }
}

/// Per-component nullspace handling for operators with a floating (all-Neumann) component.
#[derive(Clone)]
pub struct Nullspace {
    comp: Vec<u32>,
    counts: Vec<usize>,
}

impl Nullspace {
    fn build(l: &Level) -> Nullspace {
        let d = l.dims;
        let [nx, ny, nz] = d;
        let n = l.n();
        let mut comp = vec![u32::MAX; n];
        let mut counts = Vec::new();
        let mut seen = vec![false; n];
        for s in 0..n {
            if seen[s] || l.active[s] == 0 {
                continue;
            }
            let mut stack = vec![s];
            seen[s] = true;
            let mut members = vec![];
            let mut grounded = false;
            while let Some(i) = stack.pop() {
                members.push(i);
                if l.ground[i] > 0.0 {
                    grounded = true;
                }
                let (x, y, z) = (i % nx, (i / nx) % ny, i / (nx * ny));
                let mut nbrs: [(usize, f32); 6] = [(0, 0.0); 6];
                if x > 0 {
                    nbrs[0] = (i - 1, l.cx[ui(d, x, y, z)]);
                }
                if x + 1 < nx {
                    nbrs[1] = (i + 1, l.cx[ui(d, x + 1, y, z)]);
                }
                if y > 0 {
                    nbrs[2] = (i - nx, l.cy[vi(d, x, y, z)]);
                }
                if y + 1 < ny {
                    nbrs[3] = (i + nx, l.cy[vi(d, x, y + 1, z)]);
                }
                if z > 0 {
                    nbrs[4] = (i - nx * ny, l.cz[wi(d, x, y, z)]);
                }
                if z + 1 < nz {
                    nbrs[5] = (i + nx * ny, l.cz[wi(d, x, y, z + 1)]);
                }
                for (j, c) in nbrs {
                    if c > 0.0 && !seen[j] {
                        seen[j] = true;
                        stack.push(j);
                    }
                }
            }
            if !grounded {
                let id = counts.len() as u32;
                counts.push(members.len());
                for m in members {
                    comp[m] = id;
                }
            }
        }
        Nullspace { comp, counts }
    }

    pub fn is_singular(&self) -> bool {
        !self.counts.is_empty()
    }

    /// Subtract the mean of every floating component (also makes `D` compatible).
    pub fn project(&self, v: &mut [f32]) {
        if self.counts.is_empty() {
            return;
        }
        let mut sums = vec![0.0f64; self.counts.len()];
        for (i, &c) in self.comp.iter().enumerate() {
            if c != u32::MAX {
                sums[c as usize] += v[i] as f64;
            }
        }
        for (i, &c) in self.comp.iter().enumerate() {
            if c != u32::MAX {
                v[i] -= (sums[c as usize] / self.counts[c as usize] as f64) as f32;
            }
        }
    }
}

pub struct Operator {
    pub levels: Vec<Level>,
    pub null: Nullspace,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Precond {
    None,
    Jacobi,
    Multigrid,
}

pub struct CgResult {
    pub x: Vec<f32>,
    pub iters: usize,
    /// True `|D - A x| / |D|` recomputed at the end.
    pub rel_res: f64,
}

fn dot(a: &[f32], b: &[f32]) -> f64 {
    a.iter().zip(b).map(|(&x, &y)| x as f64 * y as f64).sum()
}
fn norm(a: &[f32]) -> f64 {
    dot(a, a).sqrt()
}

impl Operator {
    /// `multigrid`: build the hierarchy used by [`Precond::Multigrid`] and [`Operator::vcycle`].
    pub fn new(c: &Case, multigrid: bool) -> Operator {
        let mut levels = vec![Level::from_case(c)];
        if multigrid {
            loop {
                let l = levels.last().unwrap();
                let [nx, ny, nz] = l.dims;
                if nx % 2 != 0 || ny % 2 != 0 || nz % 2 != 0 || nx.min(ny).min(nz) <= 4 {
                    break;
                }
                let c = l.coarsen();
                levels.push(c);
            }
        }
        let null = Nullspace::build(&levels[0]);
        Operator { levels, null }
    }

    pub fn fine(&self) -> &Level {
        &self.levels[0]
    }

    pub fn apply(&self, q: &[f32], out: &mut [f32]) {
        self.fine().apply(q, out)
    }

    /// `|D - A q| / |D|` (0 when `D == 0`).
    pub fn rel_residual(&self, q: &[f32], d: &[f32]) -> f64 {
        let mut r = vec![0.0; q.len()];
        self.fine().residual(q, d, &mut r);
        let nd = norm(d);
        if nd == 0.0 {
            0.0
        } else {
            norm(&r) / nd
        }
    }

    /// One V-cycle with `pre`/`post` weighted-Jacobi sweeps, started from zero: returns `x ~ A^-1 rhs`.
    pub fn vcycle(&self, rhs: &[f32], pre: usize, post: usize) -> Vec<f32> {
        let mut x = vec![0.0; rhs.len()];
        self.vcycle_rec(0, rhs, &mut x, pre, post);
        x
    }

    fn vcycle_rec(&self, l: usize, rhs: &[f32], x: &mut [f32], pre: usize, post: usize) {
        let lev = &self.levels[l];
        let mut scratch = Vec::new();
        for v in x.iter_mut() {
            *v = 0.0;
        }
        if l + 1 == self.levels.len() {
            for _ in 0..40 {
                lev.jacobi(x, rhs, 0.8, &mut scratch);
            }
            return;
        }
        for _ in 0..pre {
            lev.jacobi(x, rhs, 0.8, &mut scratch);
        }
        let mut r = vec![0.0; x.len()];
        lev.residual(x, rhs, &mut r);
        let cd = self.levels[l + 1].dims;
        let rc = lev.restrict_sum(&r, cd);
        let mut ec = vec![0.0; rc.len()];
        self.vcycle_rec(l + 1, &rc, &mut ec, pre, post);
        lev.prolong_add(&ec, cd, x);
        for _ in 0..post {
            lev.jacobi(x, rhs, 0.8, &mut scratch);
        }
    }

    fn precond(&self, kind: Precond, r: &[f32], z: &mut [f32]) {
        match kind {
            Precond::None => z.copy_from_slice(r),
            Precond::Jacobi => {
                let l = self.fine();
                for i in 0..r.len() {
                    z[i] = if l.active[i] != 0 && l.diag[i] > 0.0 {
                        r[i] / l.diag[i]
                    } else {
                        0.0
                    };
                }
            }
            Precond::Multigrid => {
                let v = self.vcycle(r, 2, 2);
                z.copy_from_slice(&v);
            }
        }
        self.null.project(z);
    }

    /// Preconditioned CG to `|r| <= tol |D|`, in f64 vectors (the f32 operator coefficients are
    /// exact in f64; the preconditioner runs in f32). `D` is made compatible on floating components.
    /// The reported residual is evaluated in f64 on the f32-rounded solution that is returned.
    pub fn cg(
        &self,
        d: &[f32],
        x0: Option<&[f32]>,
        tol: f64,
        max_iter: usize,
        pc: Precond,
    ) -> CgResult {
        let n = d.len();
        let fine = self.fine();
        let mut rhs32 = d.to_vec();
        for i in 0..n {
            if fine.active[i] == 0 {
                rhs32[i] = 0.0;
            }
        }
        self.null.project(&mut rhs32);
        let rhs: Vec<f64> = rhs32.iter().map(|&v| v as f64).collect();
        let nrhs = rhs.iter().map(|v| v * v).sum::<f64>().sqrt();
        let mut x: Vec<f64> = match x0 {
            Some(v) => v
                .iter()
                .enumerate()
                .map(|(i, &a)| if fine.active[i] != 0 { a as f64 } else { 0.0 })
                .collect(),
            None => vec![0.0; n],
        };
        if nrhs == 0.0 {
            return CgResult {
                x: vec![0.0; n],
                iters: 0,
                rel_res: 0.0,
            };
        }
        let dot64 = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f64>();
        let mut r = vec![0.0f64; n];
        let mut ap = vec![0.0f64; n];
        fine.apply64(&x, &mut ap);
        for i in 0..n {
            r[i] = if fine.active[i] != 0 {
                rhs[i] - ap[i]
            } else {
                0.0
            };
        }
        let mut z32 = vec![0.0f32; n];
        let mut r32 = vec![0.0f32; n];
        let mut precond = |r: &[f64], z: &mut Vec<f64>| {
            for i in 0..n {
                r32[i] = r[i] as f32;
            }
            self.precond(pc, &r32, &mut z32);
            z.clear();
            z.extend(z32.iter().map(|&v| v as f64));
        };
        let mut z = Vec::new();
        precond(&r, &mut z);
        let mut p = z.clone();
        let mut rz = dot64(&r, &z);
        let mut iters = 0;
        while iters < max_iter && dot64(&r, &r).sqrt() > tol * nrhs {
            fine.apply64(&p, &mut ap);
            let pap = dot64(&p, &ap);
            if pap <= 0.0 {
                break;
            }
            let alpha = rz / pap;
            for i in 0..n {
                x[i] += alpha * p[i];
                r[i] -= alpha * ap[i];
            }
            iters += 1;
            precond(&r, &mut z);
            let rz_new = dot64(&r, &z);
            let beta = rz_new / rz;
            rz = rz_new;
            for i in 0..n {
                p[i] = z[i] + beta * p[i];
            }
        }
        let mut x32: Vec<f32> = x.iter().map(|&v| v as f32).collect();
        self.null.project(&mut x32);
        let xr: Vec<f64> = x32.iter().map(|&v| v as f64).collect();
        fine.apply64(&xr, &mut ap);
        let mut s = 0.0;
        for i in 0..n {
            if fine.active[i] != 0 {
                s += (rhs[i] - ap[i]).powi(2);
            }
        }
        CgResult {
            x: x32,
            iters,
            rel_res: s.sqrt() / nrhs,
        }
    }
}

/// Cell flux divergence of the projected velocity (see the sign note in RESULTS.md):
/// `u' = u + beta (q_hi - q_lo)` on faces with `beta > 0`, `q = 0` outside the domain and in AIR.
/// Returns `div` per FLUID cell (0 elsewhere).
pub fn projected_divergence(c: &Case, u: &[f32], v: &[f32], w: &[f32], q: &[f32]) -> Vec<f32> {
    let d = c.dims;
    let [nx, ny, nz] = d;
    let qq = |x: isize, y: isize, z: isize| -> f32 {
        if x < 0 || y < 0 || z < 0 || x >= nx as isize || y >= ny as isize || z >= nz as isize {
            return 0.0;
        }
        let i = x as usize + nx * (y as usize + ny * z as usize);
        if c.label[i] == FLUID {
            q[i]
        } else {
            0.0
        }
    };
    let mut out = vec![0.0; c.n()];
    for z in 0..nz {
        for y in 0..ny {
            for x in 0..nx {
                let i = x + nx * (y + ny * z);
                if c.label[i] != FLUID {
                    continue;
                }
                let (xi, yi, zi) = (x as isize, y as isize, z as isize);
                let mut s = 0.0;
                let mut face = |val: f32, b: f32, hi: f32, lo: f32, sign: f32| {
                    let nv = if b > 0.0 { val + b * (hi - lo) } else { val };
                    s += sign * nv;
                };
                face(
                    u[ui(d, x + 1, y, z)],
                    c.bx[ui(d, x + 1, y, z)],
                    qq(xi + 1, yi, zi),
                    qq(xi, yi, zi),
                    1.0,
                );
                face(
                    u[ui(d, x, y, z)],
                    c.bx[ui(d, x, y, z)],
                    qq(xi, yi, zi),
                    qq(xi - 1, yi, zi),
                    -1.0,
                );
                face(
                    v[vi(d, x, y + 1, z)],
                    c.by[vi(d, x, y + 1, z)],
                    qq(xi, yi + 1, zi),
                    qq(xi, yi, zi),
                    1.0,
                );
                face(
                    v[vi(d, x, y, z)],
                    c.by[vi(d, x, y, z)],
                    qq(xi, yi, zi),
                    qq(xi, yi - 1, zi),
                    -1.0,
                );
                face(
                    w[wi(d, x, y, z + 1)],
                    c.bz[wi(d, x, y, z + 1)],
                    qq(xi, yi, zi + 1),
                    qq(xi, yi, zi),
                    1.0,
                );
                face(
                    w[wi(d, x, y, z)],
                    c.bz[wi(d, x, y, z)],
                    qq(xi, yi, zi),
                    qq(xi, yi, zi - 1),
                    -1.0,
                );
                out[i] = s;
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dataset::{generate, GenConfig};

    fn case(seed: u64, ratio: Option<f32>, dims: [usize; 3]) -> Case {
        let mut cfg = GenConfig::train(dims);
        cfg.force_ratio = ratio;
        cfg.solve = false;
        generate(seed, &cfg).case
    }

    #[test]
    fn symmetric() {
        for seed in 0..6u64 {
            let c = case(seed, Some(1000.0), [16, 16, 16]);
            let op = Operator::new(&c, false);
            let n = c.n();
            let mut rng = crate::rng::Rng::new(seed + 99);
            let mut x: Vec<f32> = (0..n).map(|_| rng.normal()).collect();
            let mut y: Vec<f32> = (0..n).map(|_| rng.normal()).collect();
            for i in 0..n {
                if c.label[i] != FLUID {
                    x[i] = 0.0;
                    y[i] = 0.0;
                }
            }
            let (mut ax, mut ay) = (vec![0.0; n], vec![0.0; n]);
            op.apply(&x, &mut ax);
            op.apply(&y, &mut ay);
            let a = dot(&x, &ay);
            let b = dot(&y, &ax);
            assert!(
                (a - b).abs() <= 1e-5 * (a.abs() + b.abs() + 1e-30),
                "{a} vs {b}"
            );
            assert!(dot(&x, &ax) >= -1e-6 * norm(&x).powi(2)); // positive semi-definite
        }
    }

    #[test]
    fn stencil_matches_design_formula() {
        // Independent evaluation of (A q)_c = sum beta (q_c - q_nb) straight from the Case arrays.
        let c = case(3, Some(100.0), [16, 16, 16]);
        let op = Operator::new(&c, false);
        let n = c.n();
        let mut rng = crate::rng::Rng::new(5);
        let q: Vec<f32> = (0..n)
            .map(|i| {
                if c.label[i] == FLUID {
                    rng.normal()
                } else {
                    0.0
                }
            })
            .collect();
        let mut aq = vec![0.0; n];
        op.apply(&q, &mut aq);
        let d = c.dims;
        let [nx, ny, nz] = d;
        let mut maxerr = 0.0f32;
        for z in 0..nz {
            for y in 0..ny {
                for x in 0..nx {
                    let i = c.ci(x, y, z);
                    if c.label[i] != FLUID {
                        assert_eq!(aq[i], 0.0);
                        continue;
                    }
                    let g = |xx: isize, yy: isize, zz: isize| -> f32 {
                        if xx < 0
                            || yy < 0
                            || zz < 0
                            || xx >= nx as isize
                            || yy >= ny as isize
                            || zz >= nz as isize
                        {
                            0.0
                        } else {
                            q[c.ci(xx as usize, yy as usize, zz as usize)]
                        }
                    };
                    let (a, b, e) = (x as isize, y as isize, z as isize);
                    let s = c.bx[ui(d, x, y, z)] * (q[i] - g(a - 1, b, e))
                        + c.bx[ui(d, x + 1, y, z)] * (q[i] - g(a + 1, b, e))
                        + c.by[vi(d, x, y, z)] * (q[i] - g(a, b - 1, e))
                        + c.by[vi(d, x, y + 1, z)] * (q[i] - g(a, b + 1, e))
                        + c.bz[wi(d, x, y, z)] * (q[i] - g(a, b, e - 1))
                        + c.bz[wi(d, x, y, z + 1)] * (q[i] - g(a, b, e + 1));
                    maxerr = maxerr.max((s - aq[i]).abs());
                }
            }
        }
        assert!(maxerr < 1e-4, "max stencil mismatch {maxerr}");
    }

    #[test]
    fn cg_converges_all_preconditioners_and_projects() {
        for (seed, ratio) in [
            (1u64, 1.0),
            (2, 10.0),
            (3, 1000.0),
            (4, 1000.0),
            (5, 100.0),
            (6, 1000.0),
        ] {
            let c = case(seed, Some(ratio), [32, 32, 32]);
            let op = Operator::new(&c, true);
            let mg = op.cg(&c.d, None, 1e-6, 400, Precond::Multigrid);
            let jac = op.cg(&c.d, None, 1e-6, 3000, Precond::Jacobi);
            eprintln!(
                "seed {seed} ratio {ratio}: mg {} it res {:.2e}, jacobi {} it res {:.2e}",
                mg.iters, mg.rel_res, jac.iters, jac.rel_res
            );
            assert!(mg.rel_res < 2e-6, "mg residual {}", mg.rel_res);
            assert!(jac.rel_res < 3e-6, "jacobi residual {}", jac.rel_res);
            let diff: f64 =
                mg.x.iter()
                    .zip(&jac.x)
                    .map(|(a, b)| ((a - b) as f64).powi(2))
                    .sum::<f64>()
                    .sqrt();
            assert!(
                diff <= 1e-2 * norm(&mg.x).max(1e-12),
                "solutions differ {diff} vs {}",
                norm(&mg.x)
            );
        }
    }

    #[test]
    fn singular_closed_domain() {
        let mut cfg = GenConfig::train([16, 16, 16]);
        cfg.p_open = 0.0;
        cfg.p_surface = 0.0;
        cfg.p_solids = 0.0;
        cfg.solve = false;
        let g = generate(11, &cfg);
        let op = Operator::new(&g.case, true);
        assert!(op.null.is_singular());
        let r = op.cg(&g.case.d, None, 1e-6, 300, Precond::Multigrid);
        assert!(r.rel_res < 2e-6, "{}", r.rel_res);
        let mean: f64 = r.x.iter().map(|&v| v as f64).sum::<f64>() / r.x.len() as f64;
        assert!(
            mean.abs() < 1e-5 * norm(&r.x) / (r.x.len() as f64).sqrt() + 1e-9,
            "mean {mean}"
        );
        let sd: f64 = g.case.d.iter().map(|&v| v as f64).sum();
        assert!(sd.abs() < 1e-3 * norm(&g.case.d), "D not compatible: {sd}");
    }

    #[test]
    fn projected_velocity_is_divergence_free() {
        // No obstacle velocity: D is exactly the flux sum of the generated velocity (closed domains
        // only get their per-component mean of D removed, which is ~0 here since the wall fluxes are 0).
        for (seed, open, surface, solids) in [
            (21u64, 0.0f32, 0.0f32, 0.0f32),
            (22, 1.0, 0.0, 1.0),
            (23, 0.0, 1.0, 1.0),
        ] {
            let mut cfg = GenConfig::train([24, 24, 24]);
            cfg.p_surface = surface;
            cfg.p_open = open;
            cfg.p_solids = solids;
            cfg.obstacle_velocity = false;
            cfg.force_ratio = Some(50.0);
            cfg.solve = false;
            let g = generate(seed, &cfg);
            let op = Operator::new(&g.case, true);
            let r = op.cg(&g.case.d, None, 1e-7, 500, Precond::Multigrid);
            let div = projected_divergence(&g.case, &g.mac.u, &g.mac.v, &g.mac.w, &r.x);
            let before = projected_divergence(
                &g.case,
                &g.mac.u,
                &g.mac.v,
                &g.mac.w,
                &vec![0.0; g.case.n()],
            );
            let (nb, na) = (norm(&before), norm(&div));
            eprintln!(
                "seed {seed}: |div before| {nb:.3e}, after {na:.3e}, cg res {:.2e}",
                r.rel_res
            );
            assert!(nb > 1e-3);
            assert!(na < 2e-5 * nb, "after {na} before {nb}");
            // The sign written in DESIGN.md (u - beta*(q_hi - q_lo)) is NOT divergence free.
            let neg: Vec<f32> = r.x.iter().map(|v| -v).collect();
            let wrong = projected_divergence(&g.case, &g.mac.u, &g.mac.v, &g.mac.w, &neg);
            assert!(norm(&wrong) > 0.5 * nb, "contract sign would also work?");
        }
    }

    #[test]
    fn rbgs_adjoint_matches_finite_difference() {
        let c = case(9, Some(30.0), [8, 8, 8]);
        let l = Level::from_case(&c);
        let n = c.n();
        let mut rng = crate::rng::Rng::new(1);
        let q0: Vec<f32> = (0..n)
            .map(|i| {
                if c.label[i] == FLUID {
                    rng.normal()
                } else {
                    0.0
                }
            })
            .collect();
        let wgt: Vec<f64> = (0..n).map(|_| rng.normal() as f64).collect();
        let f = |q: &[f32]| -> f64 {
            let mut t = q.to_vec();
            l.rbgs_color(&mut t, &c.d, 0);
            l.rbgs_color(&mut t, &c.d, 1);
            t.iter().zip(&wgt).map(|(&a, &b)| a as f64 * b).sum()
        };
        let mut g: Vec<f32> = wgt.iter().map(|&v| v as f32).collect();
        l.rbgs_color_adjoint(&mut g, 1);
        l.rbgs_color_adjoint(&mut g, 0);
        for i in (0..n).step_by(7) {
            let h = 1e-1;
            let mut a = q0.clone();
            a[i] += h;
            let mut b = q0.clone();
            b[i] -= h;
            let fd = (f(&a) - f(&b)) / (2.0 * h as f64);
            assert!(
                (fd - g[i] as f64).abs() < 1e-3 * (1.0 + fd.abs()),
                "i {i}: fd {fd} adj {}",
                g[i]
            );
        }
    }
}
