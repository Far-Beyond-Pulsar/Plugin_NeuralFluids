@group(0) @binding(1) var<storage, read> uu: array<f32>;
@group(0) @binding(2) var<storage, read> vv: array<f32>;
@group(0) @binding(3) var<storage, read> ww: array<f32>;
@group(0) @binding(4) var<storage, read_write> mx: array<atomic<u32>>;
var<workgroup> sm: array<f32, 256>;
@compute @workgroup_size(8, 8, 4)
fn main(@builtin(global_invocation_id) g: vec3<u32>, @builtin(local_invocation_index) t: u32) {
  let n = p.d.xyz;
  var m = 0.0;
  if (g.x <= n.x && g.y < n.y && g.z < n.z) { m = max(m, abs(uu[g.x + (n.x + 1u) * (g.y + n.y * g.z)])); }
  if (g.x < n.x && g.y <= n.y && g.z < n.z) { m = max(m, abs(vv[g.x + n.x * (g.y + (n.y + 1u) * g.z)])); }
  if (g.x < n.x && g.y < n.y && g.z <= n.z) { m = max(m, abs(ww[g.x + n.x * (g.y + n.y * g.z)])); }
  sm[t] = m;
  workgroupBarrier();
  for (var s = 128u; s > 0u; s = s >> 1u) {
    if (t < s) { sm[t] = max(sm[t], sm[t + s]); }
    workgroupBarrier();
  }
  if (t == 0u) { atomicMax(&mx[0], bitcast<u32>(sm[0])); }
}
