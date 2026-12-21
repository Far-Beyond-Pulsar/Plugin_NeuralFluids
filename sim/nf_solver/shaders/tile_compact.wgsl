@group(0) @binding(1) var<storage, read> raw: array<u32>;
@group(0) @binding(2) var<storage, read> rawp: array<u32>;
@group(0) @binding(3) var<storage, read_write> act: array<u32>;
@group(0) @binding(4) var<storage, read_write> list: array<u32>;
@group(0) @binding(5) var<storage, read_write> count: array<atomic<u32>>;
// p.d.xyz = tile dims, p.d.w = tile count, p.a.x = dilation radius (tiles). active = dilate(raw | rawp)
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  let nt = p.d.xyz;
  let t = g.x;
  if (t >= p.d.w) { return; }
  let c = vec3<i32>(i32(t % nt.x), i32((t / nt.x) % nt.y), i32(t / (nt.x * nt.y)));
  let r = i32(p.a.x);
  var a = false;
  for (var dz = -r; dz <= r; dz++) { for (var dy = -r; dy <= r; dy++) { for (var dx = -r; dx <= r; dx++) {
    let q = c + vec3<i32>(dx, dy, dz);
    if (q.x >= 0 && q.y >= 0 && q.z >= 0 && q.x < i32(nt.x) && q.y < i32(nt.y) && q.z < i32(nt.z)) {
      let j = u32(q.x) + nt.x * (u32(q.y) + nt.y * u32(q.z));
      if (raw[j] != 0u || rawp[j] != 0u) { a = true; }
    }
  } } }
  act[t] = select(0u, 1u, a);
  if (a) { let k = atomicAdd(&count[0], 1u); list[k] = t; }
}
