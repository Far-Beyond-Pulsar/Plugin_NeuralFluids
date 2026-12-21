@group(0) @binding(1) var<storage, read_write> src: array<f32>;
@group(0) @binding(2) var<storage, read_write> dst: array<f32>;
// copy the faces (axis p.a.x) of one cell (its low face; the culled entry adds the high face of the last cell)
fn body(g: vec3<u32>) {
  var m = p.d.xyz; m[p.a.x] += 1u;
  if (g.x >= m.x || g.y >= m.y || g.z >= m.z) { return; }
  let i = g.x + m.x * (g.y + m.y * g.z);
  dst[i] = src[i];
}
