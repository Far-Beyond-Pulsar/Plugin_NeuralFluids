// Trilinear sampling template: ARR is the array name, TYPE_T its element type, LOAD_EXPR the load of element `ii`
// (plain `ARR[ii]`, or an unpack of a packed f16 copy). s0 is in array-index space (sample k sits exactly at
// index k), m the array dims.
fn ld_ARR(i: vec3<i32>, m: vec3<u32>) -> TYPE_T {
  let mi = vec3<i32>(m);
  let c = clamp(i, vec3<i32>(0), mi - vec3<i32>(1));
  let ii = u32(c.x + mi.x * (c.y + mi.y * c.z));
  return LOAD_EXPR;
}
fn samp_ARR(s0: vec3<f32>, m: vec3<u32>) -> TYPE_T {
  let s = clamp(s0, vec3<f32>(0.0), vec3<f32>(m) - vec3<f32>(1.0));
  let f = floor(s); let t = s - f; let i = vec3<i32>(f);
  let c000 = ld_ARR(i, m);
  let c100 = ld_ARR(i + vec3<i32>(1, 0, 0), m);
  let c010 = ld_ARR(i + vec3<i32>(0, 1, 0), m);
  let c110 = ld_ARR(i + vec3<i32>(1, 1, 0), m);
  let c001 = ld_ARR(i + vec3<i32>(0, 0, 1), m);
  let c101 = ld_ARR(i + vec3<i32>(1, 0, 1), m);
  let c011 = ld_ARR(i + vec3<i32>(0, 1, 1), m);
  let c111 = ld_ARR(i + vec3<i32>(1, 1, 1), m);
  return mix(mix(mix(c000, c100, t.x), mix(c010, c110, t.x), t.y), mix(mix(c001, c101, t.x), mix(c011, c111, t.x), t.y), t.z);
}
// Catmull-Rom tricubic (64 taps); the caller clamps it to the min/max of the 8 surrounding samples
fn samp_cub_ARR(s0: vec3<f32>, m: vec3<u32>) -> TYPE_T {
  let s = clamp(s0, vec3<f32>(0.0), vec3<f32>(m) - vec3<f32>(1.0));
  let f = floor(s); let t = s - f; let i = vec3<i32>(f);
  let wx = cr_w(t.x); let wy = cr_w(t.y); let wz = cr_w(t.z);
  var acc = ld_ARR(i, m) * 0.0;
  for (var dz = 0; dz < 4; dz++) { for (var dy = 0; dy < 4; dy++) { for (var dx = 0; dx < 4; dx++) {
    acc += ld_ARR(i + vec3<i32>(dx - 1, dy - 1, dz - 1), m) * (wx[dx] * wy[dy] * wz[dz]);
  } } }
  return acc;
}
struct MM_ARR { lo: TYPE_T, hi: TYPE_T };
fn mm_ARR(s0: vec3<f32>, m: vec3<u32>) -> MM_ARR {
  let s = clamp(s0, vec3<f32>(0.0), vec3<f32>(m) - vec3<f32>(1.0));
  let i = vec3<i32>(floor(s));
  var lo = ld_ARR(i, m); var hi = lo;
  for (var k = 1u; k < 8u; k++) {
    let v = ld_ARR(i + vec3<i32>(i32(k & 1u), i32((k >> 1u) & 1u), i32((k >> 2u) & 1u)), m);
    lo = min(lo, v); hi = max(hi, v);
  }
  return MM_ARR(lo, hi);
}
