@group(0) @binding(1) var<storage, read> colls: array<Coll>;
@group(0) @binding(2) var<storage, read_write> cmask: array<u32>;
// The tile mask of a collider table: one thread per (8^3-cell tile, word of 32 colliders); bit b of word w of a
// tile is set when collider 32 w + b (record 1 + 32 w + b) has bounds that, grown by the margin, reach the tile.
// The words per tile are the header's; the dispatch is indirect (`coll_mask_groups`: none without colliders).
// p.d.xyz = cell dims, p.f = (dx, margin in metres)
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  let n = p.d.xyz;
  let words = u32(colls[0].a.y);
  let td = (n + vec3<u32>(7u)) / 8u;
  let i = g.x;
  if (i >= td.x * td.y * td.z * words) { return; }
  let t = i / words;
  let w = i % words;
  let tc = vec3<u32>(t % td.x, (t / td.x) % td.y, t / (td.x * td.y));
  let dx = p.f.x;
  let lo = vec3<f32>(tc * 8u) * dx - vec3<f32>(p.f.y);
  let hi = vec3<f32>(min((tc + vec3<u32>(1u)) * 8u, n)) * dx + vec3<f32>(p.f.y);
  let count = u32(colls[0].a.x);
  var m = 0u;
  for (var b = 0u; b < 32u; b++) {
    let k = w * 32u + b;
    if (k >= count) { break; }
    let c = colls[k + 1u];
    if (all(coll_hi(c) >= lo) && all(coll_lo(c) <= hi)) { m = m | (1u << b); }
  }
  cmask[i] = m;
}
