@group(0) @binding(1) var<storage, read> cs: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> uu: array<f32>;
@group(0) @binding(3) var<storage, read> vv: array<f32>;
@group(0) @binding(4) var<storage, read> ww: array<f32>;
@group(0) @binding(5) var<storage, read> cmask: array<u32>;
@group(0) @binding(6) var<storage, read_write> emits: array<Emit>;
@group(0) @binding(7) var<storage, read_write> raw: array<u32>;
@group(0) @binding(8) var<storage, read> colls: array<Coll>;
// SCENE_COMMON
// One workgroup per 8x8x8 tile. p.d.xyz = cell dims, p.a.y nemit,
// p.f = (species eps, speed eps, collider/emitter margin in metres, dx).
// A tile is marked when any cell holds species above eps, any face speed is above eps, a collider reaches it
// (its bit in the collider tile mask, built with the margin) or an emitter (sdf) comes within the tile's bounding
// sphere + margin.
var<workgroup> flag: atomic<u32>;
@compute @workgroup_size(8, 8, 4)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>,
        @builtin(local_invocation_index) li: u32, @builtin(num_workgroups) nw: vec3<u32>) {
  if (li == 0u) { atomicStore(&flag, 0u); }
  workgroupBarrier();
  let n = p.d.xyz;
  var act = false;
  for (var h = 0u; h < 2u; h++) {
    let g = vec3<u32>(wid.x * 8u + lid.x, wid.y * 8u + lid.y, wid.z * 8u + lid.z + 4u * h);
    if (g.x < n.x && g.y < n.y && g.z < n.z) {
      let i = g.x + n.x * (g.y + n.y * g.z);
      let c = cs[i];
      if (max(max(c.x, c.y), max(c.z, c.w)) > p.f.x) { act = true; }
      let fx = g.x + (n.x + 1u) * (g.y + n.y * g.z);
      let fy = g.x + n.x * (g.y + (n.y + 1u) * g.z);
      let s = max(max(abs(uu[fx]), abs(vv[fy])), abs(ww[i]));
      if (s > p.f.y) { act = true; }
    }
  }
  if (act) { atomicStore(&flag, 1u); }
  workgroupBarrier();
  if (li == 0u) {
    var a = atomicLoad(&flag) != 0u;
    let ctr = (vec3<f32>(wid) * 8.0 + vec3<f32>(4.0)) * p.f.w;
    let rad = 6.93 * p.f.w + p.f.z;   // half diagonal of an 8 cell cube (6.93 cells) + margin
    let words = coll_words();
    let tile = wid.x + nw.x * (wid.y + nw.y * wid.z);
    for (var w = 0u; w < words; w++) { if (cmask[tile * words + w] != 0u) { a = true; } }
    for (var e = 0u; e < p.a.y; e++) { if (sdf_emit(emits[e], ctr) < rad) { a = true; } }
    raw[wid.x + nw.x * (wid.y + nw.y * wid.z)] = select(0u, 1u, a);
  }
}
