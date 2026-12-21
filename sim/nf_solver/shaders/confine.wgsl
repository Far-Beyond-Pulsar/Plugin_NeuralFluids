@group(0) @binding(1) var<storage, read_write> om: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> uu: array<f32>;
@group(0) @binding(3) var<storage, read_write> vv: array<f32>;
@group(0) @binding(4) var<storage, read_write> ww: array<f32>;
@group(0) @binding(5) var<storage, read_write> bx: array<f32>;
@group(0) @binding(6) var<storage, read_write> by: array<f32>;
@group(0) @binding(7) var<storage, read_write> bz: array<f32>;
// p.f = (dx, dt, eps, 0)
fn mag(c: vec3<i32>, n: vec3<u32>) -> f32 {
  let k = clamp(c, vec3<i32>(0), vec3<i32>(n) - vec3<i32>(1));
  return om[u32(k.x) + n.x * (u32(k.y) + n.y * u32(k.z))].w;
}
fn fcell(c: vec3<i32>, n: vec3<u32>) -> vec3<f32> {
  let k = clamp(c, vec3<i32>(0), vec3<i32>(n) - vec3<i32>(1));
  let w = om[u32(k.x) + n.x * (u32(k.y) + n.y * u32(k.z))].xyz;
  let gr = vec3<f32>(mag(k + vec3<i32>(1, 0, 0), n) - mag(k - vec3<i32>(1, 0, 0), n),
                     mag(k + vec3<i32>(0, 1, 0), n) - mag(k - vec3<i32>(0, 1, 0), n),
                     mag(k + vec3<i32>(0, 0, 1), n) - mag(k - vec3<i32>(0, 0, 1), n));
  let l = length(gr);
  if (l < 1e-9) { return vec3<f32>(0.0); }
  return p.f.z * p.f.x * cross(gr / l, w);
}
fn face(a: u32, g: vec3<u32>, n: vec3<u32>) {
  var m = n; m[a] += 1u;
  let idx = g.x + m.x * (g.y + m.y * g.z);
  var b = 0.0;
  if (a == 0u) { b = bx[idx]; } else if (a == 1u) { b = by[idx]; } else { b = bz[idx]; }
  if (b <= 0.0) { return; }
  var f = vec3<f32>(0.0);
  var cnt = 0.0;
  if (g[a] > 0u) { var lo = vec3<i32>(g); lo[a] -= 1; f += fcell(lo, n); cnt += 1.0; }
  if (g[a] < n[a]) { f += fcell(vec3<i32>(g), n); cnt += 1.0; }
  let d = p.f.y * f[a] / max(cnt, 1.0);
  if (a == 0u) { uu[idx] += d; } else if (a == 1u) { vv[idx] += d; } else { ww[idx] += d; }
}
@compute @workgroup_size(8, 8, 4)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  let n = p.d.xyz;
  if (g.y < n.y && g.z < n.z && g.x <= n.x) { face(0u, g, n); }
  if (g.x < n.x && g.z < n.z && g.y <= n.y) { face(1u, g, n); }
  if (g.x < n.x && g.y < n.y && g.z <= n.z) { face(2u, g, n); }
}
