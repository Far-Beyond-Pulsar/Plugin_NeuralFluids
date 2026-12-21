@group(0) @binding(1) var<storage, read_write> partial: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> ms: array<vec4<f32>>;
var<workgroup> sh: array<vec4<f32>, 256>;
// ms[0] = reference sums, ms[1] = latest sums; p.a.x selects the slot written, p.a.y = number of partials
@compute @workgroup_size(256)
fn main(@builtin(local_invocation_index) t: u32) {
  var a = vec4<f32>(0.0);
  for (var i = t; i < p.a.y; i += 256u) { a += partial[i]; }
  sh[t] = a;
  workgroupBarrier();
  for (var s = 128u; s > 0u; s = s >> 1u) {
    if (t < s) { sh[t] += sh[t + s]; }
    workgroupBarrier();
  }
  if (t == 0u) { ms[p.a.x] = sh[0]; }
}
