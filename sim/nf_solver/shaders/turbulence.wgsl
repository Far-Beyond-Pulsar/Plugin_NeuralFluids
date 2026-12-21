@group(0) @binding(1) var<storage, read_write> cs: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> uu: array<f32>;
@group(0) @binding(3) var<storage, read_write> vv: array<f32>;
@group(0) @binding(4) var<storage, read_write> ww: array<f32>;
@group(0) @binding(5) var<storage, read_write> bx: array<f32>;
@group(0) @binding(6) var<storage, read_write> by: array<f32>;
@group(0) @binding(7) var<storage, read_write> bz: array<f32>;
// Solenoidal random-phase forcing: v(x, t) = sum_m A_m cos(k_m . x + phi_m - w_m t) with A_m perpendicular to k_m
// (so div v = 0 analytically), 6 random modes per octave, octave o has wavenumber k0 2^o and amplitude 2^(-o/3).
// u += dt * strength * mask * v at every open face. p.d = cell dims, p.a.x = octaves, p.a.y = mask by species,
// p.a.z = seed, p.f = (dx, dt, strength, k0 = 2 pi / wavelength), p.g = (time, drift speed m/s, mask reference fraction, 0)
fn pcg(v: u32) -> u32 {
  let s = v * 747796405u + 2891336453u;
  let w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u;
  return (w >> 22u) ^ w;
}
fn rnd(k: u32) -> f32 { return f32(pcg(k) >> 8u) / 16777216.0; }
fn turb(x: vec3<f32>, t: f32) -> vec3<f32> {
  var v = vec3<f32>(0.0);
  var norm = 0.0;
  for (var o = 0u; o < p.a.x; o++) {
    let k0 = p.f.w * exp2(f32(o));
    let amp = exp2(-f32(o) / 3.0);
    for (var m = 0u; m < 6u; m++) {
      let id = (p.a.z * 64u + o * 8u + m) * 8u;
      let kd = normalize(vec3<f32>(rnd(id), rnd(id + 1u), rnd(id + 2u)) * 2.0 - vec3<f32>(1.0) + vec3<f32>(1e-3, 2e-3, 3e-3));
      let r = vec3<f32>(rnd(id + 3u), rnd(id + 4u), rnd(id + 5u)) * 2.0 - vec3<f32>(1.0);
      let A = normalize(cross(kd, r) + vec3<f32>(1e-4, 0.0, 0.0));
      let ph = 6.2831853 * rnd(id + 6u);
      let w = p.g.y * k0 * (0.5 + rnd(id + 7u));
      v += amp * A * cos(k0 * dot(kd, x) + ph - w * t);
      norm += amp * amp * 0.5;
    }
  }
  return v / sqrt(max(norm, 1e-6));
}
fn tot(c: vec4<f32>) -> f32 { return c.x + c.y + c.z + c.w; }
fn face(a: u32, g: vec3<u32>, n: vec3<u32>) {
  var m = n; m[a] += 1u;
  let idx = g.x + m.x * (g.y + m.y * g.z);
  var b = 0.0;
  if (a == 0u) { b = bx[idx]; } else if (a == 1u) { b = by[idx]; } else { b = bz[idx]; }
  if (b <= 0.0) { return; }
  var mk = 1.0;
  if (p.a.y != 0u) {
    var s = 0.0; var cnt = 0.0;
    if (g[a] > 0u) { var lo = g; lo[a] -= 1u; s += tot(cs[lo.x + n.x * (lo.y + n.y * lo.z)]); cnt += 1.0; }
    if (g[a] < n[a]) { s += tot(cs[g.x + n.x * (g.y + n.y * g.z)]); cnt += 1.0; }
    mk = smoothstep(0.0, max(p.g.z, 1e-4), s / max(cnt, 1.0));
    if (mk <= 0.0) { return; }
  }
  var fp = (vec3<f32>(g) + vec3<f32>(0.5)) * p.f.x;
  fp[a] -= 0.5 * p.f.x;
  let d = p.f.y * p.f.z * mk * turb(fp, p.g.x)[a];
  if (a == 0u) { uu[idx] += d; } else if (a == 1u) { vv[idx] += d; } else { ww[idx] += d; }
}
@compute @workgroup_size(8, 8, 4)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  let n = p.d.xyz;
  if (g.y < n.y && g.z < n.z && g.x <= n.x) { face(0u, g, n); }
  if (g.x < n.x && g.z < n.z && g.y <= n.y) { face(1u, g, n); }
  if (g.x < n.x && g.y < n.y && g.z <= n.z) { face(2u, g, n); }
}
