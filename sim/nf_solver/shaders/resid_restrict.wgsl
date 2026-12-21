@group(0) @binding(1) var<storage, read_write> lab: array<u32>;
@group(0) @binding(2) var<storage, read_write> bx: array<f32>;
@group(0) @binding(3) var<storage, read_write> by: array<f32>;
@group(0) @binding(4) var<storage, read_write> bz: array<f32>;
@group(0) @binding(5) var<storage, read_write> xq: array<f32>;
@group(0) @binding(6) var<storage, read_write> rhs: array<f32>;
@group(0) @binding(7) var<storage, read_write> rc: array<f32>;
@group(0) @binding(8) var<storage, read_write> qc: array<f32>;
// STENCIL
// fused fine residual + restriction: rhs_c = 0.5 * sum over the 8 children of (rhs - A q); also zeroes q_c
@compute @workgroup_size(8, 8, 4)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  let n = p.d.xyz;
  let nc = p.a.xyz;
  if (g.x >= nc.x || g.y >= nc.y || g.z >= nc.z) { return; }
  var sum = 0.0;
  for (var dz = 0u; dz < 2u; dz++) {
    for (var dy = 0u; dy < 2u; dy++) {
      for (var dx = 0u; dx < 2u; dx++) {
        let x = 2u * g.x + dx; let y = 2u * g.y + dy; let z = 2u * g.z + dz;
        if (x < n.x && y < n.y && z < n.z) {
          let i = x + n.x * (y + n.y * z);
          if (lab[i] == 1u) {
            let st = stencil(x, y, z, n);
            sum += rhs[i] - (st.x * xq[i] - st.y);
          }
        }
      }
    }
  }
  let ic = g.x + nc.x * (g.y + nc.y * g.z);
  rc[ic] = 0.5 * sum;
  qc[ic] = 0.0;
}
