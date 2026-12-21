@group(0) @binding(1) var<storage, read_write> labc: array<u32>;
@group(0) @binding(2) var<storage, read_write> bx: array<f32>;
@group(0) @binding(3) var<storage, read_write> by: array<f32>;
@group(0) @binding(4) var<storage, read_write> bz: array<f32>;
@group(0) @binding(5) var<storage, read_write> cbx: array<f32>;
@group(0) @binding(6) var<storage, read_write> cby: array<f32>;
@group(0) @binding(7) var<storage, read_write> cbz: array<f32>;
// coarse face coefficient = mean of the (up to 4) fine faces covering it, 0 next to a coarse SOLID cell.
// dispatch over (nc+1)^3, p.d = fine dims, p.a = coarse dims
fn ccell(x: i32, y: i32, z: i32, nc: vec3<u32>) -> u32 {
  return u32(x) + nc.x * (u32(y) + nc.y * u32(z));
}
@compute @workgroup_size(8, 8, 4)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  let n = p.d.xyz;
  let nc = p.a.xyz;
  let c = vec3<i32>(g);
  let ncs = vec3<i32>(nc);
  // axis loop
  for (var a = 0u; a < 3u; a++) {
    var ok = g[a] <= nc[a];
    for (var o = 0u; o < 3u; o++) { if (o != a && g[o] >= nc[o]) { ok = false; } }
    if (!ok) { continue; }
    // other two axes
    let o1 = (a + 1u) % 3u; let o2 = (a + 2u) % 3u;
    var sum = 0.0; var cnt = 0.0;
    for (var j = 0u; j < 2u; j++) { for (var k = 0u; k < 2u; k++) {
      var f = vec3<u32>(0u);
      f[a] = min(2u * g[a], n[a]);
      f[o1] = 2u * g[o1] + j; f[o2] = 2u * g[o2] + k;
      if (f[o1] < n[o1] && f[o2] < n[o2]) {
        var m = n; m[a] += 1u;
        let idx = f.x + m.x * (f.y + m.y * f.z);
        var b = 0.0;
        if (a == 0u) { b = bx[idx]; } else if (a == 1u) { b = by[idx]; } else { b = bz[idx]; }
        sum += b; cnt += 1.0;
      }
    } }
    var b = 0.0;
    if (cnt > 0.0) { b = sum / cnt; }
    // coarse solid neighbours
    if (g[a] > 0u) { var lo = c; lo[a] -= 1; if (labc[ccell(lo.x, lo.y, lo.z, nc)] == 2u) { b = 0.0; } }
    if (g[a] < nc[a]) { if (labc[ccell(c.x, c.y, c.z, nc)] == 2u) { b = 0.0; } }
    var mc = nc; mc[a] += 1u;
    let ic = g.x + mc.x * (g.y + mc.y * g.z);
    if (a == 0u) { cbx[ic] = b; } else if (a == 1u) { cby[ic] = b; } else { cbz[ic] = b; }
  }
}
