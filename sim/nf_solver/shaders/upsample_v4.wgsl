@group(0) @binding(1) var<storage, read_write> src: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> dst: array<vec4<f32>>;
// trilinear resampling of a cell-centred field: p.d.xyz = destination dims, p.a.xyz = source dims
fn ld(c: vec3<i32>, m: vec3<u32>) -> vec4<f32> {
  let k = clamp(c, vec3<i32>(0), vec3<i32>(m) - vec3<i32>(1));
  return src[u32(k.x) + m.x * (u32(k.y) + m.y * u32(k.z))];
}
@compute @workgroup_size(8, 8, 4)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  let n = p.d.xyz;
  if (g.x >= n.x || g.y >= n.y || g.z >= n.z) { return; }
  let m = p.a.xyz;
  let s = (vec3<f32>(g) + vec3<f32>(0.5)) * vec3<f32>(m) / vec3<f32>(n) - vec3<f32>(0.5);
  let f = floor(s); let t = s - f; let i = vec3<i32>(f);
  let v = mix(mix(mix(ld(i, m), ld(i + vec3<i32>(1, 0, 0), m), t.x), mix(ld(i + vec3<i32>(0, 1, 0), m), ld(i + vec3<i32>(1, 1, 0), m), t.x), t.y),
              mix(mix(ld(i + vec3<i32>(0, 0, 1), m), ld(i + vec3<i32>(1, 0, 1), m), t.x), mix(ld(i + vec3<i32>(0, 1, 1), m), ld(i + vec3<i32>(1, 1, 1), m), t.x), t.y), t.z);
  dst[g.x + n.x * (g.y + n.y * g.z)] = v;
}
