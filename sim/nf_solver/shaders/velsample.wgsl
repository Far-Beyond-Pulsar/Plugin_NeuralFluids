// needs globals uu, vv, ww (MAC velocity) and p.d.xyz = cell dims; p.a.z = trace order (0 RK2, 1 Euler, 2 RK3)
fn fdim(a: u32, n: vec3<u32>) -> vec3<u32> {
  var m = n;
  if (a == 0u) { m.x += 1u; } else if (a == 1u) { m.y += 1u; } else { m.z += 1u; }
  return m;
}
fn cr_w(t: f32) -> vec4<f32> {
  let t2 = t * t; let t3 = t2 * t;
  return vec4<f32>(-0.5 * t3 + t2 - 0.5 * t, 1.5 * t3 - 2.5 * t2 + 1.0, -1.5 * t3 + 2.0 * t2 + 0.5 * t, 0.5 * t3 - 0.5 * t2);
}
// velocity component a at position P (cell units, cell centres at +0.5)
fn vcomp(a: u32, P: vec3<f32>, n: vec3<u32>) -> f32 {
  var s = P - vec3<f32>(0.5);
  s[a] += 0.5;
  let m = fdim(a, n);
  if (a == 0u) { return samp_uu(s, m); }
  if (a == 1u) { return samp_vv(s, m); }
  return samp_ww(s, m);
}
fn velat(P: vec3<f32>, n: vec3<u32>) -> vec3<f32> {
  return vec3<f32>(vcomp(0u, P, n), vcomp(1u, P, n), vcomp(2u, P, n));
}
// trace by h = dt/dx (signed)
fn trace(P: vec3<f32>, h: f32, n: vec3<u32>) -> vec3<f32> {
  let v1 = velat(P, n);
  if (p.a.z == 1u) { return P + h * v1; }
  let v2 = velat(P + 0.5 * h * v1, n);
  if (p.a.z == 2u) {
    let v3 = velat(P - h * v1 + 2.0 * h * v2, n);
    return P + h * (v1 + 4.0 * v2 + v3) / 6.0;
  }
  return P + h * v2;
}
