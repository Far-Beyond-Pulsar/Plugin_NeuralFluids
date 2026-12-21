@group(0) @binding(1) var<storage, read_write> a: array<f32>;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) g: vec3<u32>) { if (g.x < p.d.x) { a[g.x] = a[g.x] * p.f.x; } }
