@group(0) @binding(1) var<storage, read_write> uu: array<f32>;
@group(0) @binding(2) var<storage, read_write> vv: array<f32>;
@group(0) @binding(3) var<storage, read_write> ww: array<f32>;
@group(0) @binding(4) var<storage, read_write> om: array<vec4<f32>>;
// cell-centred velocity of cell c (clamped to the grid): the mean of its two faces per axis
fn at(c: vec3<i32>, n: vec3<u32>) -> vec3<f32> {
  let k = vec3<u32>(clamp(c, vec3<i32>(0), vec3<i32>(n) - vec3<i32>(1)));
  let i = k.x + n.x * (k.y + n.y * k.z);
  let fx = k.x + (n.x + 1u) * (k.y + n.y * k.z);
  let fy = k.x + n.x * (k.y + (n.y + 1u) * k.z);
  return vec3<f32>(0.5 * (uu[fx] + uu[fx + 1u]), 0.5 * (vv[fy] + vv[fy + n.x]), 0.5 * (ww[i] + ww[i + n.x * n.y]));
}
@compute @workgroup_size(8, 8, 4)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  let n = p.d.xyz;
  if (g.x >= n.x || g.y >= n.y || g.z >= n.z) { return; }
  let c = vec3<i32>(g);
  let ex = vec3<i32>(1, 0, 0); let ey = vec3<i32>(0, 1, 0); let ez = vec3<i32>(0, 0, 1);
  let sx = f32(select(2, 1, g.x == 0u || g.x + 1u == n.x));
  let sy = f32(select(2, 1, g.y == 0u || g.y + 1u == n.y));
  let sz = f32(select(2, 1, g.z == 0u || g.z + 1u == n.z));
  let dvx = (at(c + ex, n) - at(c - ex, n)) / (sx * p.f.x);
  let dvy = (at(c + ey, n) - at(c - ey, n)) / (sy * p.f.x);
  let dvz = (at(c + ez, n) - at(c - ez, n)) / (sz * p.f.x);
  let w = vec3<f32>(dvy.z - dvz.y, dvz.x - dvx.z, dvx.y - dvy.x);
  om[g.x + n.x * (g.y + n.y * g.z)] = vec4<f32>(w, length(w));
}
