@group(0) @binding(1) var<storage, read_write> lab: array<u32>;
@group(0) @binding(2) var<storage, read_write> bx: array<f32>;
@group(0) @binding(3) var<storage, read_write> by: array<f32>;
@group(0) @binding(4) var<storage, read_write> bz: array<f32>;
@group(0) @binding(5) var<storage, read_write> xq: array<f32>;
@group(0) @binding(6) var<storage, read_write> rhs: array<f32>;
var<workgroup> qc: array<f32, 512>;
// One workgroup, <= 512 cells (every dim <= 8): p.a.x red-black sweeps with barriers, q in shared memory. Each
// thread owns cells t and t + 256; their stencil (the `stencil` function's coefficients, in its order and with its
// conditions) is read once into registers, so a sweep is the shared-memory loads and the update only.
@compute @workgroup_size(256)
fn main(@builtin(local_invocation_index) t: u32) {
  let n = p.d.xyz;
  let cnt = n.x * n.y * n.z;
  let nxy = n.x * n.y;
  var colour: array<u32, 2>;
  var cd: array<f32, 2>;
  var cr: array<f32, 2>;
  var cb: array<array<f32, 6>, 2>;
  var cn: array<array<u32, 6>, 2>;
  // bit k: neighbour k counts in the sum (beta > 0 and inside the grid); bit 6: the cell is FLUID
  var cm: array<u32, 2>;
  for (var c = 0u; c < 2u; c++) {
    let i = t + 256u * c;
    cm[c] = 0u;
    if (i >= cnt) { continue; }
    qc[i] = xq[i];
    let x = i % n.x; let y = (i / n.x) % n.y; let z = i / nxy;
    colour[c] = (x + y + z) & 1u;
    if (lab[i] != 1u) { continue; }
    let fx = x + (n.x + 1u) * (y + n.y * z);
    let fy = x + n.x * (y + (n.y + 1u) * z);
    let b = array<f32, 6>(bx[fx], bx[fx + 1u], by[fy], by[fy + n.x], bz[i], bz[i + nxy]);
    let inside = array<bool, 6>(x > 0u, x + 1u < n.x, y > 0u, y + 1u < n.y, z > 0u, z + 1u < n.z);
    let nbr = array<u32, 6>(i - 1u, i + 1u, i - n.x, i + n.x, i - nxy, i + nxy);
    var d = 0.0;
    var m = 64u;
    for (var k = 0u; k < 6u; k++) {
      cb[c][k] = b[k];
      cn[c][k] = nbr[k];
      if (b[k] > 0.0) { d += b[k]; if (inside[k]) { m |= 1u << k; } }
    }
    cd[c] = d;
    cr[c] = rhs[i];
    cm[c] = m;
  }
  workgroupBarrier();
  for (var sweep = 0u; sweep < p.a.x; sweep++) {
    for (var color = 0u; color < 2u; color++) {
      for (var c = 0u; c < 2u; c++) {
        if ((cm[c] & 64u) != 0u && colour[c] == color) {
          var s = 0.0;
          for (var k = 0u; k < 6u; k++) { if ((cm[c] & (1u << k)) != 0u) { s += cb[c][k] * qc[cn[c][k]]; } }
          let i = t + 256u * c;
          if (cd[c] > 0.0) { qc[i] = (cr[c] + s) / cd[c]; } else { qc[i] = 0.0; }
        }
      }
      workgroupBarrier();
    }
  }
  for (var c = 0u; c < 2u; c++) {
    let i = t + 256u * c;
    if (i < cnt) { xq[i] = qc[i]; }
  }
}
