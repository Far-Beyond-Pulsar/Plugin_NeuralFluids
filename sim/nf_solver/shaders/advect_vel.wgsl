@group(0) @binding(1) var<storage, read> uu: array<f32>;
@group(0) @binding(2) var<storage, read> vv: array<f32>;
@group(0) @binding(3) var<storage, read> ww: array<f32>;
@group(0) @binding(4) var<storage, read> phi: array<f32>;
@group(0) @binding(5) var<storage, read> hat: array<f32>;
@group(0) @binding(6) var<storage, read_write> outv: array<f32>;
// SAMP_UU
// SAMP_VV
// SAMP_WW
// SAMP_PHI
// SAMP_HAT
// VELSAMPLE
// PHI_AT
// p.a.x = axis, p.a.y = mode (see advect_scalar), p.a.z trace order, p.a.w interpolation, p.f.x = dt/dx, p.f.y = MacCormack strength
fn body(g: vec3<u32>) {
  let n = p.d.xyz;
  let a = p.a.x;
  let m = fdim(a, n);
  if (g.x >= m.x || g.y >= m.y || g.z >= m.z) { return; }
  let h = p.f.x;
  var P = vec3<f32>(g) + vec3<f32>(0.5);
  P[a] -= 0.5;
  let idx = g.x + m.x * (g.y + m.y * g.z);
  let Pb = trace(P, -h, n);
  var sb = Pb - vec3<f32>(0.5);
  sb[a] += 0.5;
  let mode = p.a.y;
  if (mode == 0u) {
    if (p.a.w == 1u) { let b = mm_phi(sb, m); outv[idx] = clamp(samp_cub_phi(sb, m), b.lo, b.hi); }
    else { outv[idx] = samp_phi(sb, m); }
    return;
  }
  if (mode == 3u) { let b = mm_phi(sb, m); outv[idx] = clamp(samp_hat(sb, m), b.lo, b.hi); return; }
  let Pf = trace(P, h, n);
  var sf = Pf - vec3<f32>(0.5);
  sf[a] += 0.5;
  let hv = hat[idx];
  let back = samp_hat(sf, m);
  if (mode == 2u) { let c = phi_at(idx); outv[idx] = c + 0.5 * (c - back); return; }
  let r = hv + 0.5 * (phi_at(idx) - back);
  let b = mm_phi(sb, m);
  let cl = clamp(r, b.lo, b.hi);
  if (p.f.y < 1.0) { outv[idx] = hv + p.f.y * (cl - hv); } else { outv[idx] = cl; }
}
// ENTRY
@compute @workgroup_size(8, 8, 4)
fn main(@builtin(global_invocation_id) g: vec3<u32>) { body(g); }
