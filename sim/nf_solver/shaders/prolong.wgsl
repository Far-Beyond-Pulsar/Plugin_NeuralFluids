@group(0) @binding(1) var<storage, read_write> lab: array<u32>;
@group(0) @binding(2) var<storage, read_write> bx: array<f32>;
@group(0) @binding(3) var<storage, read_write> by: array<f32>;
@group(0) @binding(4) var<storage, read_write> bz: array<f32>;
@group(0) @binding(5) var<storage, read_write> xq: array<f32>;
@group(0) @binding(6) var<storage, read_write> labc: array<u32>;
@group(0) @binding(7) var<storage, read_write> qc: array<f32>;
// trilinear (cell-centred, weights 3/4 and 1/4 per axis) prolongation of the coarse correction, added to q.
// Coarse neighbours that are SOLID (or outside a closed wall) are dropped and the weights renormalised
// (Neumann like); AIR (and outside an open side) neighbours count with value 0 (Dirichlet like).
@compute @workgroup_size(8, 8, 4)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  let n = p.d.xyz;
  let nc = vec3<i32>(p.a.xyz);
  if (g.x >= n.x || g.y >= n.y || g.z >= n.z) { return; }
  let i = g.x + n.x * (g.y + n.y * g.z);
  if (lab[i] != 1u) { return; }
  let fx = g.x + (n.x + 1u) * (g.y + n.y * g.z);
  let fy = g.x + n.x * (g.y + (n.y + 1u) * g.z);
  // per-axis: index of the two coarse neighbours and their weights
  var ci: array<vec3<i32>, 2>;
  var cw: array<vec3<f32>, 2>;
  for (var a = 0u; a < 3u; a++) {
    let c = i32(g[a] >> 1u);
    if ((g[a] & 1u) == 0u) {
      ci[0][a] = c - 1; cw[0][a] = 0.25; ci[1][a] = c; cw[1][a] = 0.75;
    } else {
      ci[0][a] = c; cw[0][a] = 0.75; ci[1][a] = c + 1; cw[1][a] = 0.25;
    }
  }
  // is the wall on the fine cell's side of each axis open (beta > 0)? [lo, hi]
  let open_x = vec2<bool>(bx[fx] > 0.0, bx[fx + 1u] > 0.0);
  let open_y = vec2<bool>(by[fy] > 0.0, by[fy + n.x] > 0.0);
  let open_z = vec2<bool>(bz[i] > 0.0, bz[i + n.x * n.y] > 0.0);
  var acc = 0.0;
  var wsum = 0.0;
  for (var k = 0u; k < 8u; k++) {
    let sx = k & 1u; let sy = (k >> 1u) & 1u; let sz = (k >> 2u) & 1u;
    let c = vec3<i32>(ci[sx].x, ci[sy].y, ci[sz].z);
    let w = cw[sx].x * cw[sy].y * cw[sz].z;
    var keep = true;
    var val = 0.0;
    if (c.x < 0) { keep = keep && open_x.x; } else if (c.x >= nc.x) { keep = keep && open_x.y; }
    if (c.y < 0) { keep = keep && open_y.x; } else if (c.y >= nc.y) { keep = keep && open_y.y; }
    if (c.z < 0) { keep = keep && open_z.x; } else if (c.z >= nc.z) { keep = keep && open_z.y; }
    let inside = c.x >= 0 && c.y >= 0 && c.z >= 0 && c.x < nc.x && c.y < nc.y && c.z < nc.z;
    if (keep && inside) {
      let ic = u32(c.x + nc.x * (c.y + nc.y * c.z));
      let l = labc[ic];
      if (l == 2u) { keep = false; } else if (l == 1u) { val = qc[ic]; }
    }
    if (keep) { acc += w * val; wsum += w; }
  }
  if (wsum > 0.0) { xq[i] += p.f.x * acc / wsum; }
}
