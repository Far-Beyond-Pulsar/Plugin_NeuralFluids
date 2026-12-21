@group(0) @binding(1) var<storage, read_write> lab: array<u32>;
@group(0) @binding(2) var<storage, read_write> bx: array<f32>;
@group(0) @binding(3) var<storage, read_write> by: array<f32>;
@group(0) @binding(4) var<storage, read_write> bz: array<f32>;
@group(0) @binding(5) var<storage, read_write> xq: array<f32>;
@group(0) @binding(6) var<storage, read_write> rhs: array<f32>;
// STENCIL_SH
var<workgroup> sq: array<f32, 512>;
// one workgroup, <= 512 cells (every dim <= 8): p.a.x red-black sweeps with barriers, all in shared memory
@compute @workgroup_size(256)
fn main(@builtin(local_invocation_index) t: u32) {
  let n = p.d.xyz;
  let cnt = n.x * n.y * n.z;
  for (var i = t; i < cnt; i += 256u) { sq[i] = xq[i]; }
  workgroupBarrier();
  for (var sweep = 0u; sweep < p.a.x; sweep++) {
    for (var color = 0u; color < 2u; color++) {
      for (var i = t; i < cnt; i += 256u) {
        let x = i % n.x; let y = (i / n.x) % n.y; let z = i / (n.x * n.y);
        if (((x + y + z) & 1u) == color && lab[i] == 1u) {
          let st = stencil_sh(x, y, z, n);
          if (st.x > 0.0) { sq[i] = (rhs[i] + st.y) / st.x; } else { sq[i] = 0.0; }
        }
      }
      workgroupBarrier();
    }
  }
  for (var i = t; i < cnt; i += 256u) { xq[i] = sq[i]; }
}
