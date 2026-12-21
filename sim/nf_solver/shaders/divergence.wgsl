@group(0) @binding(1) var<storage, read_write> lab: array<u32>;
@group(0) @binding(2) var<storage, read_write> uu: array<f32>;
@group(0) @binding(3) var<storage, read_write> vv: array<f32>;
@group(0) @binding(4) var<storage, read_write> ww: array<f32>;
@group(0) @binding(5) var<storage, read_write> q: array<f32>;
@group(0) @binding(6) var<storage, read_write> dd: array<f32>;
@compute @workgroup_size(8, 8, 4)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  let n = p.d.xyz;
  if (g.x >= n.x || g.y >= n.y || g.z >= n.z) { return; }
  let i = g.x + n.x * (g.y + n.y * g.z);
  if (lab[i] != 1u) { dd[i] = 0.0; q[i] = 0.0; return; }
  let fx = g.x + (n.x + 1u) * (g.y + n.y * g.z);
  let fy = g.x + n.x * (g.y + (n.y + 1u) * g.z);
  dd[i] = (uu[fx + 1u] - uu[fx]) + (vv[fy + n.x] - vv[fy]) + (ww[i + n.x * n.y] - ww[i]);
}
