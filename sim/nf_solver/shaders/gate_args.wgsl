@group(0) @binding(1) var<storage, read> full: array<u32>;
@group(0) @binding(2) var<storage, read_write> args: array<u32>;
@group(0) @binding(3) var<storage, read> scal: array<f32>;
// early-out gate of the multigrid cycles: once the device-side done flag (scal[6]) is set, every dispatch
// argument becomes 0 workgroups, so the remaining cycles cost launch overhead only. p.d.x = number of u32 slots
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  if (g.x >= p.d.x) { return; }
  args[g.x] = select(full[g.x], 0u, scal[6] > 0.5);
}
