@group(0) @binding(1) var<storage, read_write> a: array<f32>;
@group(0) @binding(2) var<storage, read_write> b: array<f32>;
@group(0) @binding(3) var<storage, read_write> o: array<f32>;
// o = a + t (b - a), p.d.x = element count, p.f.x = t
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  if (g.x < p.d.x) { o[g.x] = a[g.x] + p.f.x * (b[g.x] - a[g.x]); }
}
