@group(0) @binding(1) var<storage, read_write> lab: array<u32>;
@group(0) @binding(2) var<storage, read_write> bx: array<f32>;
@group(0) @binding(3) var<storage, read_write> by: array<f32>;
@group(0) @binding(4) var<storage, read_write> bz: array<f32>;
@group(0) @binding(5) var<storage, read_write> xq: array<f32>;
@group(0) @binding(6) var<storage, read_write> outa: array<f32>;
@group(0) @binding(7) var<storage, read_write> partial: array<f32>;
// STENCIL
var<workgroup> sh: array<f32, 256>;
@compute @workgroup_size(8, 8, 4)
fn main(@builtin(global_invocation_id) g: vec3<u32>, @builtin(local_invocation_index) t: u32,
        @builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>) {
  let n = p.d.xyz;
  var v = 0.0;
  if (g.x < n.x && g.y < n.y && g.z < n.z) {
    let i = g.x + n.x * (g.y + n.y * g.z);
    if (lab[i] == 1u) {
      let st = stencil(g.x, g.y, g.z, n);
      let ax = st.x * xq[i] - st.y;
      outa[i] = ax;
      v = ax * xq[i];
    } else { outa[i] = 0.0; }
  }
  sh[t] = v;
  workgroupBarrier();
  for (var s = 128u; s > 0u; s = s >> 1u) {
    if (t < s) { sh[t] += sh[t + s]; }
    workgroupBarrier();
  }
  if (t == 0u) {
    let w = wid.x + nw.x * (wid.y + nw.y * wid.z);
    partial[2u * w] = sh[0];
    partial[2u * w + 1u] = 0.0;
  }
}
