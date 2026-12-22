@group(0) @binding(1) var<storage, read_write> lab: array<u32>;
@group(0) @binding(2) var<storage, read_write> sid: array<u32>;
@group(0) @binding(3) var<storage, read_write> rho: array<f32>;
@group(0) @binding(4) var<storage, read_write> uu: array<f32>;
@group(0) @binding(5) var<storage, read_write> vv: array<f32>;
@group(0) @binding(6) var<storage, read_write> ww: array<f32>;
@group(0) @binding(7) var<storage, read_write> bx: array<f32>;
@group(0) @binding(8) var<storage, read_write> by: array<f32>;
@group(0) @binding(9) var<storage, read_write> bz: array<f32>;
@group(0) @binding(10) var<storage, read> colls: array<Coll>;
@group(0) @binding(11) var<storage, read_write> emits: array<Emit>;
// SCENE_COMMON
// p.a = (open mask: bit 2a lo side of axis a open, bit 2a+1 hi side; _, nemit); p.f = (rho_bg, dt, 0, dx); p.g = gravity
fn getu(a: u32, i: u32) -> f32 { if (a == 0u) { return uu[i]; } if (a == 1u) { return vv[i]; } return ww[i]; }
fn setu(a: u32, i: u32, v: f32) { if (a == 0u) { uu[i] = v; } else if (a == 1u) { vv[i] = v; } else { ww[i] = v; } }
fn setb(a: u32, i: u32, v: f32) { if (a == 0u) { bx[i] = v; } else if (a == 1u) { by[i] = v; } else { bz[i] = v; } }

fn face(a: u32, g: vec3<u32>, n: vec3<u32>) {
  var m = n; m[a] += 1u;
  let idx = g.x + m.x * (g.y + m.y * g.z);
  let rho_bg = p.f.x; let dt = p.f.y; let dx = p.f.w;
  let hasl = g[a] > 0u;
  let hash = g[a] < n[a];
  var lo = g; if (hasl) { lo[a] = g[a] - 1u; }
  let il = lo.x + n.x * (lo.y + n.y * lo.z);
  let ih = g.x + n.x * (g.y + n.y * g.z);
  var fp = (vec3<f32>(g) + vec3<f32>(0.5)) * dx;
  fp[a] -= 0.5 * dx;
  var b = 0.0;
  var wall = false;
  var wallv = 0.0;
  if (hasl && hash) {
    let ll = lab[il]; let lh = lab[ih];
    if (ll == 2u || lh == 2u) {
      wall = true;
      var s = sid[il]; if (ll != 2u) { s = sid[ih]; }
      // the normal component of the solid's velocity at the face (its spin included)
      wallv = coll_velocity(colls[s], fp)[a];
    } else if (ll == 0u && lh == 0u) { wall = true; }
    else if (ll == 0u) { b = rho_bg / rho[ih]; }
    else if (lh == 0u) { b = rho_bg / rho[il]; }
    else { b = rho_bg / (0.5 * (rho[il] + rho[ih])); }
  } else {
    var ic = ih; if (hasl) { ic = il; }
    let bit = 2u * a + select(0u, 1u, hasl);
    let open = ((p.a.x >> bit) & 1u) != 0u;
    if (lab[ic] == 2u) { wall = true; wallv = coll_velocity(colls[sid[ic]], fp)[a]; }
    else if (open && lab[ic] == 1u) { b = rho_bg / rho[ic]; }
    else { wall = true; }
  }
  setb(a, idx, b);
  if (wall) { setu(a, idx, wallv); return; }
  var v = getu(a, idx) + dt * p.g[a] * (1.0 - b);
  for (var e = 0u; e < p.a.z; e++) {
    let em = emits[e];
    if (em.c.w > 0.5) {
      let w = clamp(0.5 - sdf_emit(em, fp) / dx, 0.0, 1.0);
      v += (em.d[a] - v) * min(1.0, em.a.w * dt) * w;
    }
  }
  setu(a, idx, v);
}

fn body(g: vec3<u32>) {
  let n = p.d.xyz;
  if (g.y < n.y && g.z < n.z && g.x <= n.x) { face(0u, g, n); }
  if (g.x < n.x && g.z < n.z && g.y <= n.y) { face(1u, g, n); }
  if (g.x < n.x && g.y < n.y && g.z <= n.z) { face(2u, g, n); }
}
// ENTRY
@compute @workgroup_size(8, 8, 4)
fn main(@builtin(global_invocation_id) g: vec3<u32>) { body(g); }
