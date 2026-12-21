@group(0) @binding(1) var<storage, read_write> bx: array<f32>;
@group(0) @binding(2) var<storage, read_write> by: array<f32>;
@group(0) @binding(3) var<storage, read_write> bz: array<f32>;
@group(0) @binding(4) var<storage, read_write> q: array<f32>;
@group(0) @binding(5) var<storage, read_write> uu: array<f32>;
@group(0) @binding(6) var<storage, read_write> vv: array<f32>;
@group(0) @binding(7) var<storage, read_write> ww: array<f32>;
// max |velocity| over every face after the update (bits of a non-negative f32, reset by `divergence`): the
// reduction `maxvel` does, done here on the values just written
@group(0) @binding(8) var<storage, read_write> mx: array<atomic<u32>>;
var<workgroup> sm: array<f32, 256>;
// u' = u + beta (q_hi - q_lo)   (q is minus dt/dx p; see DESIGN note), one thread per grid node
fn lim(v: f32) -> f32 { if (p.f.x > 0.0) { return clamp(v, -p.f.x, p.f.x); } return v; }
@compute @workgroup_size(8, 8, 4)
fn main(@builtin(global_invocation_id) g: vec3<u32>, @builtin(local_invocation_index) t: u32) {
  let n = p.d.xyz;
  let ci = g.x + n.x * (g.y + n.y * g.z);
  let nxy = n.x * n.y;
  var m = 0.0;
  if (g.x <= n.x && g.y < n.y && g.z < n.z) {
    let fi = g.x + (n.x + 1u) * (g.y + n.y * g.z);
    let b = bx[fi];
    var u = uu[fi];
    if (b > 0.0) {
      var qh = 0.0; var ql = 0.0;
      if (g.x < n.x) { qh = q[ci]; }
      if (g.x > 0u) { ql = q[ci - 1u]; }
      u = lim(u + b * (qh - ql));
      uu[fi] = u;
    }
    m = max(m, abs(u));
  }
  if (g.x < n.x && g.y <= n.y && g.z < n.z) {
    let fi = g.x + n.x * (g.y + (n.y + 1u) * g.z);
    let b = by[fi];
    var v = vv[fi];
    if (b > 0.0) {
      var qh = 0.0; var ql = 0.0;
      if (g.y < n.y) { qh = q[ci]; }
      if (g.y > 0u) { ql = q[ci - n.x]; }
      v = lim(v + b * (qh - ql));
      vv[fi] = v;
    }
    m = max(m, abs(v));
  }
  if (g.x < n.x && g.y < n.y && g.z <= n.z) {
    let b = bz[ci];
    var w = ww[ci];
    if (b > 0.0) {
      var qh = 0.0; var ql = 0.0;
      if (g.z < n.z) { qh = q[ci]; }
      if (g.z > 0u) { ql = q[ci - nxy]; }
      w = lim(w + b * (qh - ql));
      ww[ci] = w;
    }
    m = max(m, abs(w));
  }
  sm[t] = m;
  workgroupBarrier();
  for (var s = 128u; s > 0u; s = s >> 1u) {
    if (t < s) { sm[t] = max(sm[t], sm[t + s]); }
    workgroupBarrier();
  }
  if (t == 0u) { atomicMax(&mx[0], bitcast<u32>(sm[0])); }
}
