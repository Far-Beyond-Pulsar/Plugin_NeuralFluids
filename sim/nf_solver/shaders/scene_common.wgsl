struct Emit { a: vec4<f32>, b: vec4<f32>, c: vec4<f32>, d: vec4<f32> };
// Emit: a = (kind 0 sphere 1 box, species, fraction, rate), b = (centre, radius), c = (half extents, applies velocity),
//       d = (velocity, 0)
fn sdf_emit(e: Emit, x: vec3<f32>) -> f32 {
  if (u32(e.a.x) == 0u) { return length(x - e.b.xyz) - e.b.w; }
  let q = abs(x - e.b.xyz) - e.c.xyz;
  return length(max(q, vec3<f32>(0.0))) + min(max(q.x, max(q.y, q.z)), 0.0);
}
