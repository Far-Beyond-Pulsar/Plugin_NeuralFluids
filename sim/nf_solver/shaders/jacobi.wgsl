@group(0) @binding(1) var<storage, read_write> lab: array<u32>;
@group(0) @binding(2) var<storage, read_write> bx: array<f32>;
@group(0) @binding(3) var<storage, read_write> by: array<f32>;
@group(0) @binding(4) var<storage, read_write> bz: array<f32>;
@group(0) @binding(5) var<storage, read_write> xq: array<f32>;
@group(0) @binding(6) var<storage, read_write> xo: array<f32>;
@group(0) @binding(7) var<storage, read_write> rhs: array<f32>;
// STENCIL
@compute @workgroup_size(8, 8, 4)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  let n = p.d.xyz;
  if (g.x >= n.x || g.y >= n.y || g.z >= n.z) { return; }
  let i = g.x + n.x * (g.y + n.y * g.z);
  if (lab[i] != 1u) { xo[i] = 0.0; return; }
  let st = stencil(g.x, g.y, g.z, n);
  var v = 0.0;
  if (st.x > 0.0) { v = mix(xq[i], (rhs[i] + st.y) / st.x, p.f.x); }
  xo[i] = v;
}
