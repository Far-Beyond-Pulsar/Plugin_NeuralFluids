@group(0) @binding(1) var<storage, read_write> lab: array<u32>;
@group(0) @binding(2) var<storage, read_write> labc: array<u32>;
@compute @workgroup_size(8, 8, 4)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  let n = p.d.xyz;
  let nc = p.a.xyz;
  if (g.x >= nc.x || g.y >= nc.y || g.z >= nc.z) { return; }
  var anyf = false; var anya = false;
  for (var dz = 0u; dz < 2u; dz++) { for (var dy = 0u; dy < 2u; dy++) { for (var dx = 0u; dx < 2u; dx++) {
    let x = 2u * g.x + dx; let y = 2u * g.y + dy; let z = 2u * g.z + dz;
    if (x < n.x && y < n.y && z < n.z) {
      let l = lab[x + n.x * (y + n.y * z)];
      if (l == 1u) { anyf = true; }
      if (l == 0u) { anya = true; }
    }
  } } }
  var r = 2u;
  if (anya) { r = 0u; } else if (anyf) { r = 1u; }
  labc[g.x + nc.x * (g.y + nc.y * g.z)] = r;
}
