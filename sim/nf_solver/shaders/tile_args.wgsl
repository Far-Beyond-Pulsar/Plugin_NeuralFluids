@group(0) @binding(1) var<storage, read_write> count: array<u32>;
@group(0) @binding(2) var<storage, read_write> args: array<u32>;
// indirect dispatch arguments: two workgroups (8x8x4) per active tile
@compute @workgroup_size(1)
fn main() { args[0] = count[0] * 2u; args[1] = 1u; args[2] = 1u; }
