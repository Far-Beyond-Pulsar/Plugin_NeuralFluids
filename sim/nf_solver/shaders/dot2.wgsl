@group(0) @binding(1) var<storage, read> a: array<f32>;
@group(0) @binding(2) var<storage, read> b: array<f32>;
@group(0) @binding(3) var<storage, read> c: array<f32>;
@group(0) @binding(4) var<storage, read> d: array<f32>;
@group(0) @binding(5) var<storage, read_write> partial: array<f32>;
var<workgroup> s0: array<f32, 256>;
var<workgroup> s1: array<f32, 256>;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) g: vec3<u32>, @builtin(local_invocation_index) t: u32, @builtin(workgroup_id) wid: vec3<u32>) {
  var v = 0.0; var w = 0.0;
  if (g.x < p.d.x) { v = a[g.x] * b[g.x]; w = c[g.x] * d[g.x]; }
  s0[t] = v; s1[t] = w;
  workgroupBarrier();
  for (var s = 128u; s > 0u; s = s >> 1u) {
    if (t < s) { s0[t] += s0[t + s]; s1[t] += s1[t + s]; }
    workgroupBarrier();
  }
  if (t == 0u) { partial[2u * wid.x] = s0[0]; partial[2u * wid.x + 1u] = s1[0]; }
}
