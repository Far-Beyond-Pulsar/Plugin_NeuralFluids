@group(0) @binding(1) var<storage, read> uu: array<f32>;
@group(0) @binding(2) var<storage, read> vv: array<f32>;
@group(0) @binding(3) var<storage, read> ww: array<f32>;
@group(0) @binding(4) var<storage, read> phi: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read> hat: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read_write> outv: array<vec4<f32>>;
// SAMP_UU
// SAMP_VV
// SAMP_WW
// SAMP_PHI
// SAMP_HAT
// VELSAMPLE
// PHI_AT
// p.a: x unused, y mode (0 semi-Lagrangian into out, 1 MacCormack correction of hat, 2 BFECC compensation of phi
// from hat, 3 BFECC final: advect hat (the compensated field), limited by phi), z trace order, w interpolation
// (0 trilinear, 1 limited Catmull-Rom for mode 0); p.f.x = dt/dx, p.f.y = MacCormack strength (1 = full correction)
fn body(g: vec3<u32>) {
  let n = p.d.xyz;
  if (g.x >= n.x || g.y >= n.y || g.z >= n.z) { return; }
  let h = p.f.x;
  let P = vec3<f32>(g) + vec3<f32>(0.5);
  let idx = g.x + n.x * (g.y + n.y * g.z);
  let sb = trace(P, -h, n) - vec3<f32>(0.5);
  let mode = p.a.y;
  if (mode == 0u) {
    if (p.a.w == 1u) { let b = mm_phi(sb, n); outv[idx] = clamp(samp_cub_phi(sb, n), b.lo, b.hi); }
    else { outv[idx] = samp_phi(sb, n); }
    return;
  }
  if (mode == 3u) { let b = mm_phi(sb, n); outv[idx] = clamp(samp_hat(sb, n), b.lo, b.hi); return; }
  let sf = trace(P, h, n) - vec3<f32>(0.5);
  if (mode == 2u) { let c = phi_at(idx); outv[idx] = c + 0.5 * (c - samp_hat(sf, n)); return; }
  let r = hat[idx] + 0.5 * (phi_at(idx) - samp_hat(sf, n));
  let b = mm_phi(sb, n);
  let cl = clamp(r, b.lo, b.hi);
  if (p.f.y < 1.0) { outv[idx] = hat[idx] + p.f.y * (cl - hat[idx]); } else { outv[idx] = cl; }
}
// ENTRY
@compute @workgroup_size(8, 8, 4)
fn main(@builtin(global_invocation_id) g: vec3<u32>) { body(g); }
