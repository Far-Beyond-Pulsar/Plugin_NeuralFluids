@group(0) @binding(1) var<storage, read> uu: array<f32>;
@group(0) @binding(2) var<storage, read> vv: array<f32>;
@group(0) @binding(3) var<storage, read> ww: array<f32>;
@group(0) @binding(4) var<storage, read_write> vc: array<vec4<f32>>;
@compute @workgroup_size(8, 8, 4)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  let n = p.d.xyz;
  if (g.x >= n.x || g.y >= n.y || g.z >= n.z) { return; }
  let i = g.x + n.x * (g.y + n.y * g.z);
  let fx = g.x + (n.x + 1u) * (g.y + n.y * g.z);
  let fy = g.x + n.x * (g.y + (n.y + 1u) * g.z);
  vc[i] = vec4<f32>(0.5 * (uu[fx] + uu[fx + 1u]), 0.5 * (vv[fy] + vv[fy + n.x]), 0.5 * (ww[i] + ww[i + n.x * n.y]), 0.0);
}
