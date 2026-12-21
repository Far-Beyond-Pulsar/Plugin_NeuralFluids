@group(0) @binding(1) var<storage, read_write> q: array<f32>;
@group(0) @binding(2) var<storage, read_write> r: array<f32>;
@group(0) @binding(3) var<storage, read_write> pd: array<f32>;
@group(0) @binding(4) var<storage, read_write> ap: array<f32>;
@group(0) @binding(5) var<storage, read_write> scal: array<f32>;
@group(0) @binding(6) var<storage, read_write> partial: array<f32>;
var<workgroup> s1: array<f32, 256>;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) g: vec3<u32>, @builtin(local_invocation_index) t: u32, @builtin(workgroup_id) wid: vec3<u32>) {
  var v = 0.0;
  if (g.x < p.d.x) {
    let al = scal[4];
    q[g.x] += al * pd[g.x];
    let rn = r[g.x] - al * ap[g.x];
    r[g.x] = rn;
    v = rn * rn;
  }
  s1[t] = v;
  workgroupBarrier();
  for (var s = 128u; s > 0u; s = s >> 1u) {
    if (t < s) { s1[t] += s1[t + s]; }
    workgroupBarrier();
  }
  if (t == 0u) { partial[2u * wid.x] = 0.0; partial[2u * wid.x + 1u] = s1[0]; }
}
