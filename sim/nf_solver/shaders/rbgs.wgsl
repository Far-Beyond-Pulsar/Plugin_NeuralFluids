@group(0) @binding(1) var<storage, read_write> lab: array<u32>;
@group(0) @binding(2) var<storage, read_write> bx: array<f32>;
@group(0) @binding(3) var<storage, read_write> by: array<f32>;
@group(0) @binding(4) var<storage, read_write> bz: array<f32>;
@group(0) @binding(5) var<storage, read_write> xq: array<f32>;
@group(0) @binding(6) var<storage, read_write> rhs: array<f32>;
// STENCIL
// dispatch over (ceil(nx/2), ny, nz): thread handles one cell of the colour p.a.x, so no lane idles
@compute @workgroup_size(8, 8, 4)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  let n = p.d.xyz;
  if (g.y >= n.y || g.z >= n.z) { return; }
  let x = 2u * g.x + ((g.y + g.z + p.a.x) & 1u);
  if (x >= n.x) { return; }
  let i = x + n.x * (g.y + n.y * g.z);
  if (lab[i] != 1u) { return; }
  let st = stencil(x, g.y, g.z, n);
  if (st.x > 0.0) { xq[i] = (rhs[i] + st.y) / st.x; } else { xq[i] = 0.0; }
}
