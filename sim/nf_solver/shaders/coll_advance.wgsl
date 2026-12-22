@group(0) @binding(1) var<storage, read_write> colls: array<Coll>;
// Kinematic colliders (a.z = 1) move by their linear velocity times p.f.x seconds; one thread per record.
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  let k = g.x + 1u;
  if (k > u32(colls[0].a.x)) { return; }
  var c = colls[k];
  if (c.a.z < 0.5) { return; }
  let d = c.lin.xyz * p.f.x;
  c.b = vec4<f32>(c.b.xyz + d, c.b.w);
  if (u32(c.a.x) == 2u) { c.c = vec4<f32>(c.c.xyz + d, c.c.w); }
  colls[k] = c;
}
