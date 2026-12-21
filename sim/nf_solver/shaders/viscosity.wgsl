@group(0) @binding(1) var<storage, read> rhs: array<f32>;
@group(0) @binding(2) var<storage, read> gin: array<f32>;
@group(0) @binding(3) var<storage, read_write> gout: array<f32>;
@group(0) @binding(4) var<storage, read> nu: array<f32>;
@group(0) @binding(5) var<storage, read> bc: array<f32>;
// one Jacobi iteration of (I - dt nu Laplacian) u = rhs on the faces of axis p.a.x; p.f.x = dt/dx^2
@compute @workgroup_size(8, 8, 4)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  let n = p.d.xyz;
  let a = p.a.x;
  var m = n; m[a] += 1u;
  if (g.x >= m.x || g.y >= m.y || g.z >= m.z) { return; }
  let idx = g.x + m.x * (g.y + m.y * g.z);
  if (bc[idx] <= 0.0) { gout[idx] = gin[idx]; return; }
  // face viscosity: mean of the two adjacent cells
  var lo = g; if (g[a] > 0u) { lo[a] = g[a] - 1u; }
  var hi = g; if (g[a] >= n[a]) { hi[a] = n[a] - 1u; }
  let nf = 0.5 * (nu[lo.x + n.x * (lo.y + n.y * lo.z)] + nu[hi.x + n.x * (hi.y + n.y * hi.z)]);
  let k = p.f.x * nf;
  var s = 0.0;
  for (var d = 0u; d < 6u; d++) {
    let ax = d >> 1u;
    var c = g;
    if ((d & 1u) == 0u) { if (g[ax] > 0u) { c[ax] = g[ax] - 1u; } } else { if (g[ax] + 1u < m[ax]) { c[ax] = g[ax] + 1u; } }
    s += gin[c.x + m.x * (c.y + m.y * c.z)];
  }
  gout[idx] = (rhs[idx] + k * s) / (1.0 + 6.0 * k);
}
