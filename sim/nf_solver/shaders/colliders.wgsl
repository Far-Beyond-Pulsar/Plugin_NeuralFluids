// The solver's collider record (`nf_solver::ColliderRecord`, 8 vec4 = 128 bytes), in the grid's metres and axes
// (origin at the domain's low corner). The one definition: the gas and liquid kernels, the solver's mask and
// advance kernels and a host that writes records on the GPU (Pulsar's gather of the frame's colliders) include it.
//
// Record 0 of a table is its header (`coll_header`): a.x the record count, a.y the mask words per tile (32 colliders
// a word, only as many as the count needs: none without colliders).
// Records 1..=count are colliders:
//   a = (kind 0 sphere / 1 box / 2 capsule, radius, 1 when kinematic (moves with `lin` on the GPU), 0)
//   b = sphere or box centre, or capsule end A
//   c = box half extents along its own axes, or capsule end B
//   lin = velocity of the shape's centre (m/s), ang = angular velocity (rad/s): the velocity at a point x is
//         lin + ang x (x - centre); a wall face takes its normal component
//   r0..r2 = the box's own axes (unit vectors in the grid's axes); identity for the other kinds
struct Coll {
  a: vec4<f32>,
  b: vec4<f32>,
  c: vec4<f32>,
  lin: vec4<f32>,
  ang: vec4<f32>,
  r0: vec4<f32>,
  r1: vec4<f32>,
  r2: vec4<f32>,
};

// The header of a table of `count` colliders.
fn coll_header(count: u32) -> Coll {
  var h: Coll;
  h.a = vec4<f32>(f32(count), f32((count + 31u) / 32u), 0.0, 0.0);
  return h;
}

// Workgroups of the tile mask's dispatch (`coll_mask.wgsl`) for `count` colliders over `tiles` tiles: 0 without
// colliders. Whoever writes the records writes this into the table's indirect arguments (x; y and z are 1).
fn coll_mask_groups(count: u32, tiles: u32) -> u32 {
  return (tiles * ((count + 31u) / 32u) + 255u) / 256u;
}

fn coll_centre(k: Coll) -> vec3<f32> {
  if (u32(k.a.x) == 2u) { return 0.5 * (k.b.xyz + k.c.xyz); }
  return k.b.xyz;
}

// Signed distance (metres) from grid point x to the collider: negative inside.
fn sdf_coll(k: Coll, x: vec3<f32>) -> f32 {
  let kind = u32(k.a.x);
  if (kind == 0u) { return length(x - k.b.xyz) - k.a.y; }
  if (kind == 1u) {
    let d = x - k.b.xyz;
    let q = abs(vec3<f32>(dot(k.r0.xyz, d), dot(k.r1.xyz, d), dot(k.r2.xyz, d))) - k.c.xyz;
    return length(max(q, vec3<f32>(0.0))) + min(max(q.x, max(q.y, q.z)), 0.0);
  }
  let pa = x - k.b.xyz;
  let ba = k.c.xyz - k.b.xyz;
  let h = clamp(dot(pa, ba) / max(dot(ba, ba), 1e-12), 0.0, 1.0);
  return length(pa - ba * h) - k.a.y;
}

// The collider's velocity at grid point x: its centre's plus its spin.
fn coll_velocity(k: Coll, x: vec3<f32>) -> vec3<f32> {
  return k.lin.xyz + cross(k.ang.xyz, x - coll_centre(k));
}

// The collider's axis-aligned bounds in the grid: low corner, then high corner.
fn coll_lo(k: Coll) -> vec3<f32> {
  let kind = u32(k.a.x);
  if (kind == 1u) { return k.b.xyz - coll_box_extent(k); }
  if (kind == 2u) { return min(k.b.xyz, k.c.xyz) - vec3<f32>(k.a.y); }
  return k.b.xyz - vec3<f32>(k.a.y);
}
fn coll_hi(k: Coll) -> vec3<f32> {
  let kind = u32(k.a.x);
  if (kind == 1u) { return k.b.xyz + coll_box_extent(k); }
  if (kind == 2u) { return max(k.b.xyz, k.c.xyz) + vec3<f32>(k.a.y); }
  return k.b.xyz + vec3<f32>(k.a.y);
}
// A box's half extent along the grid's axes.
fn coll_box_extent(k: Coll) -> vec3<f32> {
  return abs(k.r0.xyz) * k.c.x + abs(k.r1.xyz) * k.c.y + abs(k.r2.xyz) * k.c.z;
}
