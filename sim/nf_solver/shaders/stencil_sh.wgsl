// Needs globals lab, bx, by, bz, xq. Returns (sum beta, sum beta * q_neighbour); (A q)_i = d*q_i - s.
fn stencil_sh(x: u32, y: u32, z: u32, n: vec3<u32>) -> vec2<f32> {
  let i = x + n.x * (y + n.y * z);
  let fx = x + (n.x + 1u) * (y + n.y * z);
  let fy = x + n.x * (y + (n.y + 1u) * z);
  let nxy = n.x * n.y;
  var d = 0.0;
  var s = 0.0;
  var b = bx[fx];
  if (b > 0.0) { d += b; if (x > 0u) { s += b * sq[i - 1u]; } }
  b = bx[fx + 1u];
  if (b > 0.0) { d += b; if (x + 1u < n.x) { s += b * sq[i + 1u]; } }
  b = by[fy];
  if (b > 0.0) { d += b; if (y > 0u) { s += b * sq[i - n.x]; } }
  b = by[fy + n.x];
  if (b > 0.0) { d += b; if (y + 1u < n.y) { s += b * sq[i + n.x]; } }
  b = bz[i];
  if (b > 0.0) { d += b; if (z > 0u) { s += b * sq[i - nxy]; } }
  b = bz[i + nxy];
  if (b > 0.0) { d += b; if (z + 1u < n.z) { s += b * sq[i + nxy]; } }
  return vec2<f32>(d, s);
}
