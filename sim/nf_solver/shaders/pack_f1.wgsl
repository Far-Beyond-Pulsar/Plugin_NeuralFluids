@group(0) @binding(1) var<storage, read_write> src: array<f32>;
@group(0) @binding(2) var<storage, read_write> dst: array<u32>;
// f32 -> packed f16 pairs (element 2k in the low half): p.d.x = element count
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  let i = g.x;
  if (2u * i >= p.d.x) { return; }
  var b = 0.0;
  if (2u * i + 1u < p.d.x) { b = src[2u * i + 1u]; }
  dst[i] = pack2x16float(vec2<f32>(src[2u * i], b));
}
