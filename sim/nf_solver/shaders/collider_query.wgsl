// Point queries over a collider table (`colliders.wgsl`) through its tile mask: the kernel binds the records as
// `colls` and the mask as `cmask`. The mask (`coll_mask.wgsl`) holds, per 8^3-cell tile, one bit per collider whose
// bounds (grown by the table's margin) reach the tile, so a query visits only the colliders near its tile.

fn coll_count() -> u32 { return u32(colls[0].a.x); }
fn coll_words() -> u32 { return u32(colls[0].a.y); }

// The tile of cell `c` of a grid of `n` cells.
fn coll_tile(c: vec3<u32>, n: vec3<u32>) -> u32 {
  let td = (n + vec3<u32>(7u)) / 8u;
  let t = min(c / 8u, td - vec3<u32>(1u));
  return t.x + td.x * (t.y + td.y * t.z);
}

// The first collider (record index, lowest first) holding grid point x, 0 for none.
fn coll_inside(tile: u32, x: vec3<f32>) -> u32 {
  let words = coll_words();
  for (var w = 0u; w < words; w++) {
    var m = cmask[tile * words + w];
    while (m != 0u) {
      let b = firstTrailingBit(m);
      m = m & (m - 1u);
      let k = 1u + w * 32u + b;
      if (sdf_coll(colls[k], x) < 0.0) { return k; }
    }
  }
  return 0u;
}

// (signed distance to the nearest collider near the tile, its record index); (1e9, 0) for none.
fn coll_nearest(tile: u32, x: vec3<f32>) -> vec2<f32> {
  let words = coll_words();
  var best = 1.0e9;
  var id = 0u;
  for (var w = 0u; w < words; w++) {
    var m = cmask[tile * words + w];
    while (m != 0u) {
      let b = firstTrailingBit(m);
      m = m & (m - 1u);
      let k = 1u + w * 32u + b;
      let d = sdf_coll(colls[k], x);
      if (d < best) { best = d; id = k; }
    }
  }
  return vec2<f32>(best, f32(id));
}
