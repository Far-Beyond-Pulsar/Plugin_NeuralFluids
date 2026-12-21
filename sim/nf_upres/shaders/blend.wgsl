// out = a + (b - a) * t  (a linear blend keeps every coarse cell's mean as the blend of the two means)
@group(0) @binding(1) var<storage, read> a: array<f32>;
@group(0) @binding(2) var<storage, read> b: array<f32>;
@group(0) @binding(3) var<storage, read_write> o: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) g: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>) {
    let i = g.x + g.y * nw.x * 256u;
    if (i >= p.cx) { return; }
    o[i] = a[i] + (b[i] - a[i]) * p.fa;
}
