@group(0) @binding(1) var<storage, read_write> src: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> dst: array<vec2<u32>>;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  if (g.x >= p.d.x) { return; }
  let c = src[g.x];
  dst[g.x] = vec2<u32>(pack2x16float(c.xy), pack2x16float(c.zw));
}
