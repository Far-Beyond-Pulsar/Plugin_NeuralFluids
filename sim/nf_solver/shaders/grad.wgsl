@group(0) @binding(1) var<storage, read_write> bx: array<f32>;
@group(0) @binding(2) var<storage, read_write> by: array<f32>;
@group(0) @binding(3) var<storage, read_write> bz: array<f32>;
@group(0) @binding(4) var<storage, read_write> q: array<f32>;
@group(0) @binding(5) var<storage, read_write> uu: array<f32>;
@group(0) @binding(6) var<storage, read_write> vv: array<f32>;
@group(0) @binding(7) var<storage, read_write> ww: array<f32>;
// u' = u + beta (q_hi - q_lo)   (q is minus dt/dx p; see DESIGN note), one thread per grid node
fn lim(v: f32) -> f32 { if (p.f.x > 0.0) { return clamp(v, -p.f.x, p.f.x); } return v; }
@compute @workgroup_size(8, 8, 4)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  let n = p.d.xyz;
  if (g.x > n.x || g.y > n.y || g.z > n.z) { return; }
  let ci = g.x + n.x * (g.y + n.y * g.z);
  let nxy = n.x * n.y;
  if (g.x <= n.x && g.y < n.y && g.z < n.z) {
    let fi = g.x + (n.x + 1u) * (g.y + n.y * g.z);
    let b = bx[fi];
    if (b > 0.0) {
      var qh = 0.0; var ql = 0.0;
      if (g.x < n.x) { qh = q[ci]; }
      if (g.x > 0u) { ql = q[ci - 1u]; }
      uu[fi] = lim(uu[fi] + b * (qh - ql));
    }
  }
  if (g.x < n.x && g.y <= n.y && g.z < n.z) {
    let fi = g.x + n.x * (g.y + (n.y + 1u) * g.z);
    let b = by[fi];
    if (b > 0.0) {
      var qh = 0.0; var ql = 0.0;
      if (g.y < n.y) { qh = q[ci]; }
      if (g.y > 0u) { ql = q[ci - n.x]; }
      vv[fi] = lim(vv[fi] + b * (qh - ql));
    }
  }
  if (g.x < n.x && g.y < n.y && g.z <= n.z) {
    let b = bz[ci];
    if (b > 0.0) {
      var qh = 0.0; var ql = 0.0;
      if (g.z < n.z) { qh = q[ci]; }
      if (g.z > 0u) { ql = q[ci - nxy]; }
      ww[ci] = lim(ww[ci] + b * (qh - ql));
    }
  }
}
