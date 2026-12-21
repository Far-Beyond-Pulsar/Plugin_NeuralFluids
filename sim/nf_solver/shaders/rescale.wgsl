@group(0) @binding(1) var<storage, read_write> cs: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> ms: array<vec4<f32>>;
// global mass fix of the advection step: c *= (sum before) / (sum after), per species, clamped to 1
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  if (g.x >= p.d.x) { return; }
  let a = ms[1];
  let r = select(vec4<f32>(1.0), ms[0] / a, a > vec4<f32>(1e-9));
  cs[g.x] = min(cs[g.x] * r, vec4<f32>(1.0));
}
