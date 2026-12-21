@group(0) @binding(1) var<storage, read_write> partial: array<f32>;
@group(0) @binding(2) var<storage, read_write> scal: array<f32>;
// scal: 0 mean, 1 rz, 2 rr, 3 tol2*|b|^2, 4 alpha, 5 beta, 6 done
var<workgroup> s0: array<f32, 256>;
var<workgroup> s1: array<f32, 256>;
@compute @workgroup_size(256)
fn main(@builtin(local_invocation_index) t: u32) {
  var a0 = 0.0; var a1 = 0.0;
  for (var i = t; i < p.a.y; i += 256u) { a0 += partial[2u * i]; a1 += partial[2u * i + 1u]; }
  s0[t] = a0; s1[t] = a1;
  workgroupBarrier();
  for (var s = 128u; s > 0u; s = s >> 1u) {
    if (t < s) { s0[t] += s0[t + s]; s1[t] += s1[t + s]; }
    workgroupBarrier();
  }
  if (t != 0u) { return; }
  let S0 = s0[0]; let S1 = s1[0];
  let op = p.a.x;
  if (op == 0u) { scal[0] = S0 / max(S1, 1.0); }
  else if (op == 1u) { scal[3] = S0 * p.f.x; scal[6] = 0.0; }
  else if (op == 2u) { scal[1] = S0; scal[2] = S1; if (S1 <= scal[3]) { scal[6] = 1.0; } else { scal[6] = 0.0; } }
  else if (op == 3u) {
    if (scal[6] > 0.5 || S0 <= 0.0) { scal[4] = 0.0; } else { scal[4] = scal[1] / S0; }
  }
  else if (op == 4u) { scal[2] = S1; if (S1 <= scal[3]) { scal[6] = 1.0; } }
  else if (op == 5u) {
    if (scal[6] > 0.5 || scal[1] <= 0.0) { scal[5] = 0.0; } else { scal[5] = max(0.0, (S0 - S1) / scal[1]); }
    scal[1] = S0;
  }
}
