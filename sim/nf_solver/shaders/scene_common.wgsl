struct Coll { a: vec4<f32>, b: vec4<f32>, c: vec4<f32>, d: vec4<f32> };
struct Emit { a: vec4<f32>, b: vec4<f32>, c: vec4<f32>, d: vec4<f32> };
// Coll: a.x kind (0 sphere, 1 box, 2 capsule), a.y radius, b centre / capsule end A, c box half extents / end B, d velocity
// Emit: a = (kind 0 sphere 1 box, species, fraction, rate), b = (centre, radius), c = (half extents, applies velocity),
//       d = (velocity, 0)
fn sdf_coll(k: Coll, x: vec3<f32>) -> f32 {
  let kind = u32(k.a.x);
  if (kind == 0u) { return length(x - k.b.xyz) - k.a.y; }
  if (kind == 1u) {
    let q = abs(x - k.b.xyz) - k.c.xyz;
    return length(max(q, vec3<f32>(0.0))) + min(max(q.x, max(q.y, q.z)), 0.0);
  }
  let pa = x - k.b.xyz;
  let ba = k.c.xyz - k.b.xyz;
  let h = clamp(dot(pa, ba) / max(dot(ba, ba), 1e-12), 0.0, 1.0);
  return length(pa - ba * h) - k.a.y;
}
fn sdf_emit(e: Emit, x: vec3<f32>) -> f32 {
  if (u32(e.a.x) == 0u) { return length(x - e.b.xyz) - e.b.w; }
  let q = abs(x - e.b.xyz) - e.c.xyz;
  return length(max(q, vec3<f32>(0.0))) + min(max(q.x, max(q.y, q.z)), 0.0);
}
