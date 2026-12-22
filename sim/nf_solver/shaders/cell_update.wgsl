@group(0) @binding(1) var<storage, read_write> cs: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> lab: array<u32>;
@group(0) @binding(3) var<storage, read_write> sid: array<u32>;
@group(0) @binding(4) var<storage, read_write> rho: array<f32>;
@group(0) @binding(5) var<storage, read_write> nu: array<f32>;
@group(0) @binding(6) var<storage, read_write> ext: array<f32>;
@group(0) @binding(7) var<storage, read> colls: array<Coll>;
@group(0) @binding(8) var<storage, read_write> emits: array<Emit>;
@group(0) @binding(9) var<storage, read_write> sp: array<vec4<f32>>;
@group(0) @binding(10) var<storage, read> cmask: array<u32>;
// SCENE_COMMON
// p.a.y nemit (the colliders: the table in `colls`, its header first, and its tile mask); p.f = (rho_bg, dt, nu_bg, dx)
// sp[0] densities, sp[1] kinematic viscosities, sp[2] extinctions, sp[3] dissipation rates (per species, vec4)
fn body(g: vec3<u32>) {
  let n = p.d.xyz;
  if (g.x >= n.x || g.y >= n.y || g.z >= n.z) { return; }
  let i = g.x + n.x * (g.y + n.y * g.z);
  let rho_bg = p.f.x; let dt = p.f.y; let nu_bg = p.f.z; let dx = p.f.w;
  let pos = (vec3<f32>(g) + vec3<f32>(0.5)) * dx;
  // the collider holding the cell (its record index), 0 for none
  let s = coll_inside(coll_tile(g, n), pos);
  sid[i] = s;
  if (s > 0u) { lab[i] = 2u; cs[i] = vec4<f32>(0.0); rho[i] = rho_bg; nu[i] = nu_bg; ext[i] = 0.0; return; }
  lab[i] = 1u;
  var c = cs[i] * exp(-dt * sp[3]);
  for (var e = 0u; e < p.a.y; e++) {
    let em = emits[e];
    let w = clamp(0.5 - sdf_emit(em, pos) / dx, 0.0, 1.0);
    if (w > 0.0 && em.a.y >= 0.0) {
      let k = u32(em.a.y);
      let r = min(1.0, em.a.w * dt) * w;
      c[k] += (em.a.z - c[k]) * r;
    }
  }
  c = max(c, vec4<f32>(0.0));
  let tot = c.x + c.y + c.z + c.w;
  if (tot > 1.0) { c = c / tot; }
  let tt = min(tot, 1.0);
  cs[i] = c;
  rho[i] = rho_bg * (1.0 - tt) + dot(c, sp[0]);
  nu[i] = nu_bg * (1.0 - tt) + dot(c, sp[1]);
  ext[i] = dot(c, sp[2]);
}
// ENTRY
@compute @workgroup_size(8, 8, 4)
fn main(@builtin(global_invocation_id) g: vec3<u32>) { body(g); }
