@group(0) @binding(1) var<storage, read_write> q: array<f32>;
@group(0) @binding(2) var<storage, read_write> qh: array<f32>;
// warm start by linear extrapolation in time: guess = q + theta (q - q_previous_step); keeps q for the next step
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  if (g.x >= p.d.x) { return; }
  let c = q[g.x];
  q[g.x] = c + p.f.x * (c - qh[g.x]);
  qh[g.x] = c;
}
