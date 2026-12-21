//! CPU analysis of one slice of a solver state for the debug view: density, speed, vorticity, pressure q,
//! divergence and the solid mask, all on the cell grid of the slice (`w` x `h` cells, row 0 = bottom).
use nf_solver::fluid::FluidSystem;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Axis {
    /// the x-y plane (looking along z), image up = +y
    Z,
    /// the x-z plane (looking down), image up = +z
    Y,
}

#[derive(Clone, Copy, Debug)]
pub enum DensityMode {
    /// sum of species fractions (smoke concentration, 0..1)
    Fraction,
    /// mixture density in kg/m^3
    Rho,
}

pub struct Slice {
    pub w: usize,
    pub h: usize,
    pub density: Vec<f32>,
    pub speed: Vec<f32>,
    pub vort: Vec<f32>,
    pub q: Vec<f32>,
    /// |div u| in 1/s over fluid cells (0 elsewhere)
    pub div: Vec<f32>,
    pub solid: Vec<bool>,
    /// whole-grid maxima for the footer
    pub umax: f32,
    pub div_max: f32,
}

pub fn read_slice(f: &FluidSystem, axis: Axis, frac: f32, mode: DensityMode) -> Slice {
    let d = f.cfg.dims.map(|x| x as usize);
    let dx = f.cfg.dx;
    let [u, v, w] = f.read_velocity();
    let q: Vec<f32> = f.gpu.read(&f.g.q, f.n_cells());
    let lab = f.read_labels();
    let sp = f.read_species();
    let rho = f.read_density();
    let n_species = f.cfg.species.len();
    let cc = |x: usize, y: usize, z: usize| -> [f32; 3] {
        let ui = |x: usize, y: usize, z: usize| x + (d[0] + 1) * (y + d[1] * z);
        let vi = |x: usize, y: usize, z: usize| x + d[0] * (y + (d[1] + 1) * z);
        let wi = |x: usize, y: usize, z: usize| x + d[0] * (y + d[1] * z);
        [0.5 * (u[ui(x, y, z)] + u[ui(x + 1, y, z)]), 0.5 * (v[vi(x, y, z)] + v[vi(x, y + 1, z)]), 0.5 * (w[wi(x, y, z)] + w[wi(x, y, z + 1)])]
    };
    let idx = |x: usize, y: usize, z: usize| x + d[0] * (y + d[1] * z);
    let (sw, sh, depth) = match axis {
        Axis::Z => (d[0], d[1], d[2]),
        Axis::Y => (d[0], d[2], d[1]),
    };
    let k = ((frac * depth as f32) as usize).min(depth - 1);
    let mut s = Slice {
        w: sw,
        h: sh,
        density: vec![0.0; sw * sh],
        speed: vec![0.0; sw * sh],
        vort: vec![0.0; sw * sh],
        q: vec![0.0; sw * sh],
        div: vec![0.0; sw * sh],
        solid: vec![false; sw * sh],
        umax: 0.0,
        div_max: 0.0,
    };
    for b in 0..sh {
        for a in 0..sw {
            let (x, y, z) = match axis {
                Axis::Z => (a, b, k),
                Axis::Y => (a, k, b),
            };
            let i = idx(x, y, z);
            let o = a + sw * b;
            s.solid[o] = lab[i] == 2;
            s.density[o] = match mode {
                DensityMode::Fraction => (0..n_species).map(|c| sp[i][c]).sum::<f32>(),
                DensityMode::Rho => rho[i],
            };
            let c = cc(x, y, z);
            s.speed[o] = (c[0] * c[0] + c[1] * c[1] + c[2] * c[2]).sqrt();
            s.q[o] = q[i];
            if lab[i] == 1 {
                let ui = |x: usize, y: usize, z: usize| x + (d[0] + 1) * (y + d[1] * z);
                let vi = |x: usize, y: usize, z: usize| x + d[0] * (y + (d[1] + 1) * z);
                let wi = |x: usize, y: usize, z: usize| x + d[0] * (y + d[1] * z);
                let dv = (u[ui(x + 1, y, z)] - u[ui(x, y, z)]) + (v[vi(x, y + 1, z)] - v[vi(x, y, z)]) + (w[wi(x, y, z + 1)] - w[wi(x, y, z)]);
                s.div[o] = (dv / dx).abs();
            }
            // vorticity from central differences of the cell-centred velocity
            let at = |dx_: i32, dy_: i32, dz_: i32| -> [f32; 3] {
                let cl = |v: usize, dv: i32, n: usize| ((v as i32 + dv).clamp(0, n as i32 - 1)) as usize;
                cc(cl(x, dx_, d[0]), cl(y, dy_, d[1]), cl(z, dz_, d[2]))
            };
            let span = |v: usize, n: usize| -> f32 {
                let lo = if v == 0 { 0 } else { 1 };
                let hi = if v + 1 >= n { 0 } else { 1 };
                (lo + hi) as f32
            };
            let (sx, sy, sz) = (span(x, d[0]), span(y, d[1]), span(z, d[2]));
            let (xp, xm) = (at(1, 0, 0), at(-1, 0, 0));
            let (yp, ym) = (at(0, 1, 0), at(0, -1, 0));
            let (zp, zm) = (at(0, 0, 1), at(0, 0, -1));
            let h = dx;
            let wx = (yp[2] - ym[2]) / (sy * h) - (zp[1] - zm[1]) / (sz * h);
            let wy = (zp[0] - zm[0]) / (sz * h) - (xp[2] - xm[2]) / (sx * h);
            let wz = (xp[1] - xm[1]) / (sx * h) - (yp[0] - ym[0]) / (sy * h);
            s.vort[o] = (wx * wx + wy * wy + wz * wz).sqrt();
        }
    }
    // whole-grid maxima
    let mut umax = 0.0f32;
    for i in 0..d[0] * d[1] * d[2] {
        let (x, y, z) = (i % d[0], (i / d[0]) % d[1], i / (d[0] * d[1]));
        let c = cc(x, y, z);
        umax = umax.max((c[0] * c[0] + c[1] * c[1] + c[2] * c[2]).sqrt());
    }
    s.umax = umax;
    s.div_max = s.div.iter().cloned().fold(0.0, f32::max);
    s
}
