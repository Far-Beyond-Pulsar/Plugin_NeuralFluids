// FLIP/PIC liquid kernels. Sections: `// @common`, `// @snippet NAME`, `// @kernel NAME NBUF` (bindings 1..NBUF).
// Parameter block `p`: d = (nx, ny, nz, _), a = u32 slots, f = (dx, 1/dx, kernel-specific, kernel-specific), g = kernel-specific.

// @common
struct P { d: vec4<u32>, a: vec4<u32>, f: vec4<f32>, g: vec4<f32> };
@group(0) @binding(0) var<uniform> p: P;
struct Emit { a: vec4<f32>, b: vec4<f32>, c: vec4<f32>, d: vec4<f32> };
const SW: f32 = 65536.0;

fn pidx(g: vec3<u32>, nw: vec3<u32>) -> u32 { return g.x + g.y * nw.x * 64u; }
fn cell_of(x: vec3<f32>, n: vec3<u32>) -> vec3<u32> {
  return vec3<u32>(clamp(floor(x * p.f.y), vec3<f32>(0.0), vec3<f32>(n) - vec3<f32>(1.0)));
}
fn cidx(c: vec3<u32>, n: vec3<u32>) -> u32 { return c.x + n.x * (c.y + n.y * c.z); }

// @snippet sdf
// after nf_solver's collider queries (`collider_query.wgsl`): needs `colls` (the table, its header first) and
// `cmask` (its tile mask); `tile` is the tile of the point (`coll_tile`)
// (distance to the nearest collider, its record index; 0 for none)
fn world_sdf(x: vec3<f32>, tile: u32) -> vec2<f32> {
  return coll_nearest(tile, x);
}
fn world_grad(x: vec3<f32>, tile: u32) -> vec3<f32> {
  let e = 0.25 * p.f.x;
  let gx = world_sdf(x + vec3<f32>(e, 0.0, 0.0), tile).x - world_sdf(x - vec3<f32>(e, 0.0, 0.0), tile).x;
  let gy = world_sdf(x + vec3<f32>(0.0, e, 0.0), tile).x - world_sdf(x - vec3<f32>(0.0, e, 0.0), tile).x;
  let gz = world_sdf(x + vec3<f32>(0.0, 0.0, e), tile).x - world_sdf(x - vec3<f32>(0.0, 0.0, e), tile).x;
  let g = vec3<f32>(gx, gy, gz);
  let l = length(g);
  if (l < 1e-9) { return vec3<f32>(0.0, 1.0, 0.0); }
  return g / l;
}

// @snippet samp
fn SN_NAME(x: vec3<f32>) -> f32 {
  let n = vec3<i32>(p.d.xyz);
  var m = n; m[SN_COMP] += 1;
  var s = x * p.f.y - vec3<f32>(0.5);
  s[SN_COMP] += 0.5;
  let b = vec3<i32>(floor(s));
  let f = s - vec3<f32>(b);
  var acc = 0.0;
  for (var c = 0u; c < 8u; c++) {
    let o = vec3<i32>(i32(c & 1u), i32((c >> 1u) & 1u), i32((c >> 2u) & 1u));
    let i = clamp(b + o, vec3<i32>(0), m - vec3<i32>(1));
    let w3 = select(vec3<f32>(1.0) - f, f, o == vec3<i32>(1));
    acc += w3.x * w3.y * w3.z * SN_ARR[u32(i.x + m.x * (i.y + m.y * i.z))];
  }
  return acc;
}

// ---------------------------------------------------------------------------------------------------
// particles -> grid: fixed-point atomics (exactly order independent), trilinear weights
// p.a.x = particle slots
// @kernel p2g 10
@group(0) @binding(1) var<storage, read> pos: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> vel: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> un: array<atomic<i32>>;
@group(0) @binding(4) var<storage, read_write> vn: array<atomic<i32>>;
@group(0) @binding(5) var<storage, read_write> wn: array<atomic<i32>>;
@group(0) @binding(6) var<storage, read_write> uw: array<atomic<i32>>;
@group(0) @binding(7) var<storage, read_write> vw: array<atomic<i32>>;
@group(0) @binding(8) var<storage, read_write> ww: array<atomic<i32>>;
@group(0) @binding(9) var<storage, read_write> dens: array<atomic<i32>>;
@group(0) @binding(10) var<storage, read_write> occ: array<atomic<i32>>;

fn add_face(a: u32, idx: u32, num: i32, w: i32) {
  if (a == 0u) { atomicAdd(&un[idx], num); atomicAdd(&uw[idx], w); }
  else if (a == 1u) { atomicAdd(&vn[idx], num); atomicAdd(&vw[idx], w); }
  else { atomicAdd(&wn[idx], num); atomicAdd(&ww[idx], w); }
}
fn splat(a: u32, x: vec3<f32>, v: f32, n: vec3<u32>) {
  var m = vec3<i32>(n); m[a] += 1;
  var s = x * p.f.y - vec3<f32>(0.5);
  s[a] += 0.5;
  let b = vec3<i32>(floor(s));
  let f = s - vec3<f32>(b);
  for (var c = 0u; c < 8u; c++) {
    let o = vec3<i32>(i32(c & 1u), i32((c >> 1u) & 1u), i32((c >> 2u) & 1u));
    let i = b + o;
    if (any(i < vec3<i32>(0)) || any(i >= m)) { continue; }
    let w3 = select(vec3<f32>(1.0) - f, f, o == vec3<i32>(1));
    let w = w3.x * w3.y * w3.z;
    let wi = i32(round(w * SW));
    if (wi == 0) { continue; }
    add_face(a, u32(i.x + m.x * (i.y + m.y * i.z)), i32(round(w * v * SW)), wi);
  }
}
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>) {
  let i = pidx(g, nw);
  if (i >= p.a.x) { return; }
  let pr = pos[i];
  if (pr.w < 0.0) { return; }
  let n = p.d.xyz;
  let x = pr.xyz;
  let v = vel[i].xyz;
  splat(0u, x, v.x, n);
  splat(1u, x, v.y, n);
  splat(2u, x, v.z, n);
  // cell centred density per species
  let nc = n.x * n.y * n.z;
  let sp = u32(clamp(round(pr.w), 0.0, 3.0));
  let s = x * p.f.y - vec3<f32>(0.5);
  let b = vec3<i32>(floor(s));
  let f = s - vec3<f32>(b);
  for (var c = 0u; c < 8u; c++) {
    let o = vec3<i32>(i32(c & 1u), i32((c >> 1u) & 1u), i32((c >> 2u) & 1u));
    let q = b + o;
    if (any(q < vec3<i32>(0)) || any(q >= vec3<i32>(n))) { continue; }
    let w3 = select(vec3<f32>(1.0) - f, f, o == vec3<i32>(1));
    let wi = i32(round(w3.x * w3.y * w3.z * SW));
    if (wi == 0) { continue; }
    atomicAdd(&dens[sp * nc + u32(q.x) + n.x * (u32(q.y) + n.y * u32(q.z))], wi);
  }
  atomicAdd(&occ[cidx(cell_of(x, n), n)], 1);
}

// ---------------------------------------------------------------------------------------------------
// face velocity = momentum / weight; mask 1 where known
// @kernel normalize 12
@group(0) @binding(1) var<storage, read_write> un: array<atomic<i32>>;
@group(0) @binding(2) var<storage, read_write> vn: array<atomic<i32>>;
@group(0) @binding(3) var<storage, read_write> wn: array<atomic<i32>>;
@group(0) @binding(4) var<storage, read_write> uw: array<atomic<i32>>;
@group(0) @binding(5) var<storage, read_write> vw: array<atomic<i32>>;
@group(0) @binding(6) var<storage, read_write> ww: array<atomic<i32>>;
@group(0) @binding(7) var<storage, read_write> uu: array<f32>;
@group(0) @binding(8) var<storage, read_write> vv: array<f32>;
@group(0) @binding(9) var<storage, read_write> wv: array<f32>;
@group(0) @binding(10) var<storage, read_write> mu: array<u32>;
@group(0) @binding(11) var<storage, read_write> mv: array<u32>;
@group(0) @binding(12) var<storage, read_write> mw: array<u32>;
fn face(a: u32, g: vec3<u32>, n: vec3<u32>) {
  var m = n; m[a] += 1u;
  let idx = g.x + m.x * (g.y + m.y * g.z);
  var num = 0; var w = 0;
  if (a == 0u) { num = atomicLoad(&un[idx]); w = atomicLoad(&uw[idx]); }
  else if (a == 1u) { num = atomicLoad(&vn[idx]); w = atomicLoad(&vw[idx]); }
  else { num = atomicLoad(&wn[idx]); w = atomicLoad(&ww[idx]); }
  var val = 0.0; var mk = 0u;
  if (w > 0) { val = f32(num) / f32(w); mk = 1u; }
  if (a == 0u) { uu[idx] = val; mu[idx] = mk; }
  else if (a == 1u) { vv[idx] = val; mv[idx] = mk; }
  else { wv[idx] = val; mw[idx] = mk; }
}
@compute @workgroup_size(8, 8, 4)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  let n = p.d.xyz;
  if (g.y < n.y && g.z < n.z && g.x <= n.x) { face(0u, g, n); }
  if (g.x < n.x && g.z < n.z && g.y <= n.y) { face(1u, g, n); }
  if (g.x < n.x && g.y < n.y && g.z <= n.z) { face(2u, g, n); }
}

// ---------------------------------------------------------------------------------------------------
// labels, per-cell density and viscosity, normalised particle density
// p.f = (dx, 1/dx, particles per cell, reference density); the colliders: `colls` and its tile mask
// @kernel cells 10
@group(0) @binding(1) var<storage, read_write> occ: array<atomic<i32>>;
@group(0) @binding(2) var<storage, read_write> dens: array<atomic<i32>>;
@group(0) @binding(3) var<storage, read> colls: array<Coll>;
@group(0) @binding(4) var<storage, read_write> lab: array<u32>;
@group(0) @binding(5) var<storage, read_write> sid: array<u32>;
@group(0) @binding(6) var<storage, read_write> rho: array<f32>;
@group(0) @binding(7) var<storage, read_write> nu: array<f32>;
@group(0) @binding(8) var<storage, read_write> cn: array<f32>;
@group(0) @binding(9) var<storage, read> sp: array<vec4<f32>>;
@group(0) @binding(10) var<storage, read> cmask: array<u32>;
// SDF
@compute @workgroup_size(8, 8, 4)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  let n = p.d.xyz;
  if (g.x >= n.x || g.y >= n.y || g.z >= n.z) { return; }
  let i = cidx(g, n);
  let nc = n.x * n.y * n.z;
  let centre = (vec3<f32>(g) + vec3<f32>(0.5)) * p.f.x;
  let wd = world_sdf(centre, coll_tile(g, n));
  if (wd.x < 0.0) { lab[i] = 2u; sid[i] = u32(wd.y); rho[i] = p.f.w; nu[i] = 0.0; cn[i] = 0.0; return; }
  sid[i] = 0u;
  var W = 0.0; var R = 0.0; var V = 0.0;
  for (var k = 0u; k < 4u; k++) {
    let w = f32(atomicLoad(&dens[k * nc + i])) / SW;
    W += w; R += w * sp[0][k]; V += w * sp[1][k];
  }
  cn[i] = W / p.f.z;
  if (atomicLoad(&occ[i]) > 0) {
    lab[i] = 1u;
    if (W > 1e-6) { rho[i] = R / W; nu[i] = V / W; } else { rho[i] = sp[0].x; nu[i] = sp[1].x; }
  } else {
    lab[i] = 0u; rho[i] = p.f.w; nu[i] = 0.0;
  }
}

// ---------------------------------------------------------------------------------------------------
// density correction field: minus the gradient of the over-density (cell units); p.f.z = threshold
// @kernel push 3
@group(0) @binding(1) var<storage, read> cn: array<f32>;
@group(0) @binding(2) var<storage, read> lab: array<u32>;
@group(0) @binding(3) var<storage, read_write> push: array<vec4<f32>>;
fn sval(c: vec3<i32>, self_v: f32, n: vec3<u32>) -> f32 {
  if (any(c < vec3<i32>(0)) || any(c >= vec3<i32>(n))) { return self_v; }
  let j = cidx(vec3<u32>(c), n);
  if (lab[j] == 2u) { return self_v; }
  return max(cn[j] - p.f.z, 0.0);
}
@compute @workgroup_size(8, 8, 4)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  let n = p.d.xyz;
  if (g.x >= n.x || g.y >= n.y || g.z >= n.z) { return; }
  let i = cidx(g, n);
  if (lab[i] != 1u) { push[i] = vec4<f32>(0.0); return; }
  let c = vec3<i32>(g);
  let s0 = max(cn[i] - p.f.z, 0.0);
  let gx = sval(c + vec3<i32>(1, 0, 0), s0, n) - sval(c - vec3<i32>(1, 0, 0), s0, n);
  let gy = sval(c + vec3<i32>(0, 1, 0), s0, n) - sval(c - vec3<i32>(0, 1, 0), s0, n);
  let gz = sval(c + vec3<i32>(0, 0, 1), s0, n) - sval(c - vec3<i32>(0, 0, 1), s0, n);
  push[i] = vec4<f32>(-0.5 * gx, -0.5 * gy, -0.5 * gz, s0);
}

// ---------------------------------------------------------------------------------------------------
// extrapolate face velocities into unknown faces, one layer per pass (p.a.x = pass k, 1-based).
// mask 1 = known from particles, k+1 = set in pass k. Faces next to a solid cell are never sources.
// @kernel extrap 7
@group(0) @binding(1) var<storage, read> lab: array<u32>;
@group(0) @binding(2) var<storage, read_write> mu: array<u32>;
@group(0) @binding(3) var<storage, read_write> mv: array<u32>;
@group(0) @binding(4) var<storage, read_write> mw: array<u32>;
@group(0) @binding(5) var<storage, read_write> uu: array<f32>;
@group(0) @binding(6) var<storage, read_write> vv: array<f32>;
@group(0) @binding(7) var<storage, read_write> wv: array<f32>;
fn getm(a: u32, i: u32) -> u32 { if (a == 0u) { return mu[i]; } if (a == 1u) { return mv[i]; } return mw[i]; }
fn setm(a: u32, i: u32, v: u32) { if (a == 0u) { mu[i] = v; } else if (a == 1u) { mv[i] = v; } else { mw[i] = v; } }
fn getv(a: u32, i: u32) -> f32 { if (a == 0u) { return uu[i]; } if (a == 1u) { return vv[i]; } return wv[i]; }
fn setv(a: u32, i: u32, v: f32) { if (a == 0u) { uu[i] = v; } else if (a == 1u) { vv[i] = v; } else { wv[i] = v; } }
fn solid_face(a: u32, g: vec3<u32>, n: vec3<u32>) -> bool {
  if (g[a] > 0u) { var lo = g; lo[a] = g[a] - 1u; if (lab[cidx(lo, n)] == 2u) { return true; } }
  if (g[a] < n[a]) { if (lab[cidx(g, n)] == 2u) { return true; } }
  return false;
}
fn face(a: u32, g: vec3<u32>, n: vec3<u32>) {
  var m = n; m[a] += 1u;
  let idx = g.x + m.x * (g.y + m.y * g.z);
  if (getm(a, idx) != 0u) { return; }
  if (solid_face(a, g, n)) { return; }
  let k = p.a.x;
  var s = 0.0; var c = 0.0;
  for (var d = 0u; d < 6u; d++) {
    let ax = d >> 1u;
    var q = vec3<i32>(g);
    if ((d & 1u) == 0u) { q[ax] -= 1; } else { q[ax] += 1; }
    if (any(q < vec3<i32>(0)) || any(q >= vec3<i32>(m))) { continue; }
    let qq = vec3<u32>(q);
    let qi = qq.x + m.x * (qq.y + m.y * qq.z);
    let mk = getm(a, qi);
    if (mk >= 1u && mk <= k && !solid_face(a, qq, n)) { s += getv(a, qi); c += 1.0; }
  }
  if (c > 0.0) { setv(a, idx, s / c); setm(a, idx, k + 1u); }
}
@compute @workgroup_size(8, 8, 4)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  let n = p.d.xyz;
  if (g.y < n.y && g.z < n.z && g.x <= n.x) { face(0u, g, n); }
  if (g.x < n.x && g.z < n.z && g.y <= n.y) { face(1u, g, n); }
  if (g.x < n.x && g.y < n.y && g.z <= n.z) { face(2u, g, n); }
}

// ---------------------------------------------------------------------------------------------------
// projection coefficients, wall velocities, the saved pre-force velocity (FLIP) and gravity.
// p.a = (open mask), p.f = (dx, 1/dx, dt, reference density), p.g = gravity; a wall face takes the normal
// component of its solid's velocity there (`coll_velocity`: its spin included)
// @kernel faces 13
@group(0) @binding(1) var<storage, read> lab: array<u32>;
@group(0) @binding(2) var<storage, read> sid: array<u32>;
@group(0) @binding(3) var<storage, read> rho: array<f32>;
@group(0) @binding(4) var<storage, read> colls: array<Coll>;
@group(0) @binding(5) var<storage, read_write> uu: array<f32>;
@group(0) @binding(6) var<storage, read_write> vv: array<f32>;
@group(0) @binding(7) var<storage, read_write> wv: array<f32>;
@group(0) @binding(8) var<storage, read_write> uo: array<f32>;
@group(0) @binding(9) var<storage, read_write> vo: array<f32>;
@group(0) @binding(10) var<storage, read_write> wo: array<f32>;
@group(0) @binding(11) var<storage, read_write> bx: array<f32>;
@group(0) @binding(12) var<storage, read_write> by: array<f32>;
@group(0) @binding(13) var<storage, read_write> bz: array<f32>;
fn getu(a: u32, i: u32) -> f32 { if (a == 0u) { return uu[i]; } if (a == 1u) { return vv[i]; } return wv[i]; }
fn setu(a: u32, i: u32, v: f32) { if (a == 0u) { uu[i] = v; } else if (a == 1u) { vv[i] = v; } else { wv[i] = v; } }
fn seto(a: u32, i: u32, v: f32) { if (a == 0u) { uo[i] = v; } else if (a == 1u) { vo[i] = v; } else { wo[i] = v; } }
fn setb(a: u32, i: u32, v: f32) { if (a == 0u) { bx[i] = v; } else if (a == 1u) { by[i] = v; } else { bz[i] = v; } }
fn face(a: u32, g: vec3<u32>, n: vec3<u32>) {
  var m = n; m[a] += 1u;
  let idx = g.x + m.x * (g.y + m.y * g.z);
  let rho_ref = p.f.w; let dt = p.f.z;
  let hasl = g[a] > 0u;
  let hash = g[a] < n[a];
  var lo = g; if (hasl) { lo[a] = g[a] - 1u; }
  let il = cidx(lo, n);
  let ih = cidx(g, n);
  var fp = (vec3<f32>(g) + vec3<f32>(0.5)) * p.f.x;
  fp[a] -= 0.5 * p.f.x;
  var b = 0.0;
  var wall = false;
  var wallv = 0.0;
  if (hasl && hash) {
    let ll = lab[il]; let lh = lab[ih];
    if (ll == 2u || lh == 2u) {
      wall = true;
      var s = sid[il]; if (ll != 2u) { s = sid[ih]; }
      wallv = coll_velocity(colls[s], fp)[a];
    } else if (ll == 0u && lh == 0u) { b = 0.0; }
    else if (ll == 0u) { b = rho_ref / rho[ih]; }
    else if (lh == 0u) { b = rho_ref / rho[il]; }
    else { b = rho_ref / (0.5 * (rho[il] + rho[ih])); }
  } else {
    var ic = ih; if (hasl) { ic = il; }
    let bit = 2u * a + select(0u, 1u, hasl);
    let open = ((p.a.x >> bit) & 1u) != 0u;
    if (lab[ic] == 2u) { wall = true; wallv = coll_velocity(colls[sid[ic]], fp)[a]; }
    else if (open) { if (lab[ic] == 1u) { b = rho_ref / rho[ic]; } }
    else { wall = true; }
  }
  setb(a, idx, b);
  var v = getu(a, idx);
  if (wall) { v = wallv; }
  seto(a, idx, v);
  if (!wall) { v += dt * p.g[a]; }
  setu(a, idx, v);
}
@compute @workgroup_size(8, 8, 4)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  let n = p.d.xyz;
  if (g.y < n.y && g.z < n.z && g.x <= n.x) { face(0u, g, n); }
  if (g.x < n.x && g.z < n.z && g.y <= n.y) { face(1u, g, n); }
  if (g.x < n.x && g.y < n.y && g.z <= n.z) { face(2u, g, n); }
}

// ---------------------------------------------------------------------------------------------------
// one Jacobi iteration of (I - dt nu Laplacian) u = rhs on every projected face; p.f.z = dt / dx^2
// @kernel visc 14
@group(0) @binding(1) var<storage, read> ru: array<f32>;
@group(0) @binding(2) var<storage, read> rv: array<f32>;
@group(0) @binding(3) var<storage, read> rw: array<f32>;
@group(0) @binding(4) var<storage, read> iu: array<f32>;
@group(0) @binding(5) var<storage, read> iv: array<f32>;
@group(0) @binding(6) var<storage, read> iw: array<f32>;
@group(0) @binding(7) var<storage, read_write> ou: array<f32>;
@group(0) @binding(8) var<storage, read_write> ov: array<f32>;
@group(0) @binding(9) var<storage, read_write> ow: array<f32>;
@group(0) @binding(10) var<storage, read> bx: array<f32>;
@group(0) @binding(11) var<storage, read> by: array<f32>;
@group(0) @binding(12) var<storage, read> bz: array<f32>;
@group(0) @binding(13) var<storage, read> nu: array<f32>;
@group(0) @binding(14) var<storage, read> lab: array<u32>;
fn getr(a: u32, i: u32) -> f32 { if (a == 0u) { return ru[i]; } if (a == 1u) { return rv[i]; } return rw[i]; }
fn geti(a: u32, i: u32) -> f32 { if (a == 0u) { return iu[i]; } if (a == 1u) { return iv[i]; } return iw[i]; }
fn seto(a: u32, i: u32, v: f32) { if (a == 0u) { ou[i] = v; } else if (a == 1u) { ov[i] = v; } else { ow[i] = v; } }
fn getb(a: u32, i: u32) -> f32 { if (a == 0u) { return bx[i]; } if (a == 1u) { return by[i]; } return bz[i]; }
fn face(a: u32, g: vec3<u32>, n: vec3<u32>) {
  var m = n; m[a] += 1u;
  let idx = g.x + m.x * (g.y + m.y * g.z);
  let b = getb(a, idx);
  if (b <= 0.0) { seto(a, idx, geti(a, idx)); return; }
  var lo = g; if (g[a] > 0u) { lo[a] = g[a] - 1u; }
  var hi = g; if (g[a] >= n[a]) { hi[a] = n[a] - 1u; }
  let il = cidx(lo, n); let ih = cidx(hi, n);
  var nf = 0.0;
  if (lab[il] == 1u && lab[ih] == 1u) { nf = 0.5 * (nu[il] + nu[ih]); }
  else if (lab[il] == 1u) { nf = nu[il]; } else { nf = nu[ih]; }
  let k = p.f.z * nf;
  var s = 0.0;
  for (var d = 0u; d < 6u; d++) {
    let ax = d >> 1u;
    var c = g;
    if ((d & 1u) == 0u) { if (g[ax] > 0u) { c[ax] = g[ax] - 1u; } } else { if (g[ax] + 1u < m[ax]) { c[ax] = g[ax] + 1u; } }
    s += geti(a, c.x + m.x * (c.y + m.y * c.z));
  }
  seto(a, idx, (getr(a, idx) + k * s) / (1.0 + 6.0 * k));
}
@compute @workgroup_size(8, 8, 4)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  let n = p.d.xyz;
  if (g.y < n.y && g.z < n.z && g.x <= n.x) { face(0u, g, n); }
  if (g.x < n.x && g.z < n.z && g.y <= n.y) { face(1u, g, n); }
  if (g.x < n.x && g.y < n.y && g.z <= n.z) { face(2u, g, n); }
}

// ---------------------------------------------------------------------------------------------------
// grid -> particles (FLIP/PIC), RK2 advection, density correction, collisions, kill outside open sides.
// p.a = (particle slots, _, _, open mask), p.f = (dx, 1/dx, flip ratio, dt),
// p.g = (collider margin in metres, friction, max speed, density push strength in metres)
// @kernel g2p 13
@group(0) @binding(1) var<storage, read_write> pos: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> vel: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> uu: array<f32>;
@group(0) @binding(4) var<storage, read> vv: array<f32>;
@group(0) @binding(5) var<storage, read> wv: array<f32>;
@group(0) @binding(6) var<storage, read> uo: array<f32>;
@group(0) @binding(7) var<storage, read> vo: array<f32>;
@group(0) @binding(8) var<storage, read> wo: array<f32>;
@group(0) @binding(9) var<storage, read> push: array<vec4<f32>>;
@group(0) @binding(10) var<storage, read> lab: array<u32>;
@group(0) @binding(11) var<storage, read> colls: array<Coll>;
@group(0) @binding(12) var<storage, read_write> maxs: array<atomic<u32>>;
@group(0) @binding(13) var<storage, read> cmask: array<u32>;
// SDF
// SAMP su uu 0
// SAMP sv vv 1
// SAMP sw wv 2
// SAMP suo uo 0
// SAMP svo vo 1
// SAMP swo wo 2
fn samp_push(x: vec3<f32>) -> vec3<f32> {
  let n = vec3<i32>(p.d.xyz);
  let s = x * p.f.y - vec3<f32>(0.5);
  let b = vec3<i32>(floor(s));
  let f = s - vec3<f32>(b);
  var acc = vec3<f32>(0.0);
  for (var c = 0u; c < 8u; c++) {
    let o = vec3<i32>(i32(c & 1u), i32((c >> 1u) & 1u), i32((c >> 2u) & 1u));
    let i = clamp(b + o, vec3<i32>(0), n - vec3<i32>(1));
    let w3 = select(vec3<f32>(1.0) - f, f, o == vec3<i32>(1));
    acc += w3.x * w3.y * w3.z * push[u32(i.x + n.x * (i.y + n.y * i.z))].xyz;
  }
  return acc;
}
var<workgroup> red: array<f32, 64>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>, @builtin(local_invocation_index) li: u32) {
  let i = pidx(g, nw);
  var spd = 0.0;
  if (i < p.a.x) {
    let pr = pos[i];
    if (pr.w >= 0.0) {
      let n = p.d.xyz;
      let dx = p.f.x; let dt = p.f.w;
      var x = pr.xyz;
      var v = vel[i].xyz;
      let vn = vec3<f32>(su(x), sv(x), sw(x));
      let vold = vec3<f32>(suo(x), svo(x), swo(x));
      v = p.f.z * (v + (vn - vold)) + (1.0 - p.f.z) * vn;
      let vmax = p.g.z;
      let sp0 = length(v);
      var dead = !(sp0 == sp0);
      if (sp0 > vmax) { v = v * (vmax / sp0); }
      // RK2 advection with the grid velocity
      let L = vec3<f32>(n) * dx;
      let xm = clamp(x + 0.5 * dt * vn, vec3<f32>(0.0), L);
      let v2 = vec3<f32>(su(xm), sv(xm), sw(xm));
      var x1 = x + dt * v2;
      // density correction
      x1 += samp_push(x) * p.g.w;
      // domain
      let wm = 0.05 * dx;
      for (var a = 0u; a < 3u; a++) {
        let lo_open = ((p.a.w >> (2u * a)) & 1u) != 0u;
        let hi_open = ((p.a.w >> (2u * a + 1u)) & 1u) != 0u;
        if (x1[a] < 0.0 && lo_open) { dead = true; }
        if (x1[a] > L[a] && hi_open) { dead = true; }
        if (!(lo_open && x1[a] < wm) && x1[a] < wm) { x1[a] = wm; if (v[a] < 0.0) { v[a] = 0.0; } }
        if (!(hi_open && x1[a] > L[a] - wm) && x1[a] > L[a] - wm) { x1[a] = L[a] - wm; if (v[a] > 0.0) { v[a] = 0.0; } }
      }
      // colliders
      if (coll_count() > 0u) {
        for (var it = 0u; it < 3u; it++) {
          let ci = cell_of(x1, n);
          let tile = coll_tile(ci, n);
          let wd = world_sdf(x1, tile);
          var lim = p.g.x;
          if (lab[cidx(ci, n)] == 2u) { lim = max(lim, 0.95 * dx); }
          if (wd.x < lim) {
            let nrm = world_grad(x1, tile);
            x1 += nrm * (lim - wd.x);
            let vs = coll_velocity(colls[u32(wd.y)], x1);
            let vr = v - vs;
            let vnn = dot(vr, nrm);
            if (vnn < 0.0) {
              var vt = vr - nrm * vnn;
              let lt = length(vt);
              if (lt > 1e-6) { vt = vt * max(0.0, 1.0 - p.g.y * (-vnn) / lt); }
              v = vs + vt;
            }
          }
        }
      }
      if (dead) {
        pos[i] = vec4<f32>(-1.0e4, -1.0e4, -1.0e4, -1.0);
        vel[i] = vec4<f32>(0.0);
      } else {
        pos[i] = vec4<f32>(x1, pr.w);
        vel[i] = vec4<f32>(v, 0.0);
        spd = length(v);
      }
    }
  }
  red[li] = spd;
  workgroupBarrier();
  for (var s = 32u; s > 0u; s = s >> 1u) {
    if (li < s) { red[li] = max(red[li], red[li + s]); }
    workgroupBarrier();
  }
  if (li == 0u && red[0] > 0.0) { atomicMax(&maxs[0], bitcast<u32>(red[0])); }
}

// ---------------------------------------------------------------------------------------------------
// emitters: spawn p.d.x particles of emitter p.d.w into the ring starting at slot p.d.y (capacity p.d.z), only into dead slots
// p.a.x = seed, p.f.x = substep dt
// Emit: a = (kind 0 sphere 1 box 2 nozzle, species, velocity jitter, 0), b = (centre, radius), c = (half extents, 0), d = (velocity, 0)
// @kernel spawn 3
@group(0) @binding(1) var<storage, read_write> pos: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> vel: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> emits: array<Emit>;
fn pcg(v: u32) -> u32 {
  let s = v * 747796405u + 2891336453u;
  let w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u;
  return (w >> 22u) ^ w;
}
fn rnd(st: ptr<function, u32>) -> f32 {
  *st = pcg(*st);
  return f32(*st >> 8u) * (1.0 / 16777216.0);
}
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>) {
  let j = pidx(g, nw);
  if (j >= p.d.x) { return; }
  let slot = (p.d.y + j) % p.d.z;
  if (pos[slot].w >= 0.0) { return; }
  let e = emits[p.d.w];
  var st = pcg(p.a.x * 2654435761u + j * 40503u + 12345u);
  st = pcg(st ^ (p.d.w * 977u));
  let kind = u32(e.a.x);
  var x = e.b.xyz;
  var v = e.d.xyz;
  if (kind == 0u) {
    var q = vec3<f32>(0.0);
    for (var t = 0u; t < 16u; t++) {
      q = vec3<f32>(rnd(&st), rnd(&st), rnd(&st)) * 2.0 - vec3<f32>(1.0);
      if (dot(q, q) <= 1.0) { break; }
    }
    x = e.b.xyz + q * e.b.w;
  } else if (kind == 1u) {
    let q = vec3<f32>(rnd(&st), rnd(&st), rnd(&st)) * 2.0 - vec3<f32>(1.0);
    x = e.b.xyz + q * e.c.xyz;
  } else {
    let speed = max(length(v), 1e-6);
    let dir = v / speed;
    var helper = vec3<f32>(0.0, 1.0, 0.0);
    if (abs(dir.y) > 0.9) { helper = vec3<f32>(1.0, 0.0, 0.0); }
    let t1 = normalize(cross(dir, helper));
    let t2 = cross(dir, t1);
    let r = e.b.w * sqrt(rnd(&st));
    let a = 6.2831853 * rnd(&st);
    x = e.b.xyz + t1 * (r * cos(a)) + t2 * (r * sin(a)) + dir * (speed * p.f.x * rnd(&st));
  }
  if (e.a.z > 0.0) {
    let q = vec3<f32>(rnd(&st), rnd(&st), rnd(&st)) * 2.0 - vec3<f32>(1.0);
    v += q * (e.a.z * length(e.d.xyz));
  }
  pos[slot] = vec4<f32>(x, e.a.y);
  vel[slot] = vec4<f32>(v, 0.0);
}

// ---------------------------------------------------------------------------------------------------
// particles appended in slots p.a.x..p.a.y that start within p.g.x metres of a collider are dropped (dead), so a
// fill keeps out of the colliders whatever wrote them (the CPU or a host on the GPU).
// p.f = (dx, 1/dx, _, _)
// @kernel cull_fill 4
@group(0) @binding(1) var<storage, read_write> pos: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> vel: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> colls: array<Coll>;
@group(0) @binding(4) var<storage, read> cmask: array<u32>;
// SDF
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>) {
  let i = p.a.x + pidx(g, nw);
  if (i >= p.a.y) { return; }
  let pr = pos[i];
  if (pr.w < 0.0) { return; }
  let n = p.d.xyz;
  if (world_sdf(pr.xyz, coll_tile(cell_of(pr.xyz, n), n)).x < p.g.x) {
    pos[i] = vec4<f32>(-1.0e4, -1.0e4, -1.0e4, -1.0);
    vel[i] = vec4<f32>(0.0);
  }
}

// ---------------------------------------------------------------------------------------------------
// Render-rate interpolation of the particles. prev = positions before the last step, cur = positions after it,
// vel = velocities after it. p.d.x = slots, p.f.x = alpha, p.f.y = simulation step, p.a.x = mode:
//   0 blend:       prev + alpha (cur - prev)               (a state between the two simulation states)
//   1 extrapolate: cur + vel * (alpha * step)              (ahead of the last state, no lag)
// A dead slot (w < 0) in either state, or a jump of more than p.f.z metres (a recycled slot), takes the current value.
// @kernel pblend 4
@group(0) @binding(1) var<storage, read> prev: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> cur: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> vel: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> outp: array<vec4<f32>>;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  let i = g.x;
  if (i >= p.d.x) { return; }
  let c = cur[i];
  var r = c;
  if (c.w >= 0.0) {
    if (p.a.x == 0u) {
      let a = prev[i];
      if (a.w >= 0.0 && length(c.xyz - a.xyz) < p.f.z) { r = vec4<f32>(a.xyz + p.f.x * (c.xyz - a.xyz), c.w); }
    } else {
      r = vec4<f32>(c.xyz + vel[i].xyz * (p.f.x * p.f.y), c.w);
    }
  }
  outp[i] = r;
}
