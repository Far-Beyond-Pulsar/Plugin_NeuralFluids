//!use frame_collision
//!use neural_fluids_volume_row
//!use nf_solver_colliders

// The colliders of one simulated volume, gathered on the GPU: every placed collider of the frame
// (`PlacedCollider`, the plugin's collision table) mapped into the volume's grid (its own axes, metres from its
// low corner), kept when it reaches the grid (grown by a margin), and written in row order into the solver's
// collider table (`Coll`, nf_solver's record; record 0 the header). One workgroup; it also sizes the dispatch that
// rebuilds the solver's tile mask before its next step: none when no collider reaches the grid.
//
// Shapes: spheres and boxes are exact (a box keeps its rotation); a capsule is exact; a cylinder or cone becomes
// the capsule inside it (its caps end at the flat ends), as the solver knows spheres, boxes and capsules. The
// velocity of a record is the row's linear and angular velocity in the grid's axes: the solver evaluates
// `lin + ang x (x - centre)` at each wall face.

struct GatherParams {
    // The volume's row (its band) in the volume rows.
    band: u32,
    // Colliders the solver's table holds, and the 8^3-cell tiles of its grid.
    capacity: u32,
    tiles: u32,
    _pad: u32,
    // xyz the grid's size in metres, w how far outside it a collider still counts (metres).
    size: vec4<f32>,
}

@group(0) @binding(0) var<uniform> gp: GatherParams;
@group(0) @binding(1) var<storage, read> volumes: array<VolumeRow>;
@group(0) @binding(2) var<storage, read> placed: array<PlacedCollider>;
@group(0) @binding(3) var<storage, read_write> records: array<Coll>;
// The indirect arguments of the solver's tile mask dispatch.
@group(0) @binding(4) var<storage, read_write> mask_args: array<u32>;

const GATHER_GROUP: u32 = 256u;
var<workgroup> wg_scan: array<u32, 256>;
var<workgroup> wg_base: u32;

// A frame point in the volume's grid: the row maps the frame into the box's [-1, 1]^3 (axis i over half extent i).
fn gather_grid_point(v: VolumeRow, p: vec3<f32>) -> vec3<f32> {
    let b = vec3<f32>(dot(v.inv0.xyz, p) + v.inv0.w, dot(v.inv1.xyz, p) + v.inv1.w, dot(v.inv2.xyz, p) + v.inv2.w);
    return v.extent.xyz * (b + vec3<f32>(1.0));
}

// A frame direction in the grid's axes (rigid: the box's unit axes).
fn gather_grid_vector(v: VolumeRow, d: vec3<f32>) -> vec3<f32> {
    return v.extent.xyz * vec3<f32>(dot(v.inv0.xyz, d), dot(v.inv1.xyz, d), dot(v.inv2.xyz, d));
}

// The placed collider as the solver's record in the volume's grid; `a.x` is -1 for a row that holds no shape
// the solver can take (unplaced, singular or a kind this mapping predates).
fn gather_record(v: VolumeRow, c: PlacedCollider) -> Coll {
    var k: Coll;
    k.a = vec4<f32>(-1.0, 0.0, 0.0, 0.0);
    k.r0 = vec4<f32>(1.0, 0.0, 0.0, 0.0);
    k.r1 = vec4<f32>(0.0, 1.0, 0.0, 0.0);
    k.r2 = vec4<f32>(0.0, 0.0, 1.0, 0.0);
    if !collision_shape_known(c.kind) {
        return k;
    }
    // The shape's local axes in the frame: the columns of the inverse of the row's 3x3 (frame to local).
    let r0 = c.inv0.xyz;
    let r1 = c.inv1.xyz;
    let r2 = c.inv2.xyz;
    let det = dot(r0, cross(r1, r2));
    if abs(det) < 1e-12 {
        return k;
    }
    let l0 = gather_grid_vector(v, cross(r1, r2) / det);
    let l1 = gather_grid_vector(v, cross(r2, r0) / det);
    let l2 = gather_grid_vector(v, cross(r0, r1) / det);
    let scale = vec3<f32>(length(l0), length(l1), length(l2));
    let centre = gather_grid_point(v, c.centre.xyz);
    let dims = max(c.dims.xyz, vec3<f32>(0.0));
    k.lin = vec4<f32>(gather_grid_vector(v, c.linear_velocity.xyz), 0.0);
    k.ang = vec4<f32>(gather_grid_vector(v, c.angular_velocity.xyz), 0.0);
    k.b = vec4<f32>(centre, 0.0);
    if c.kind == COLLISION_SHAPE_SPHERE {
        k.a = vec4<f32>(0.0, dims.x * max(scale.x, max(scale.y, scale.z)), 0.0, 0.0);
        return k;
    }
    if c.kind == COLLISION_SHAPE_BOX {
        k.a = vec4<f32>(1.0, 0.0, 0.0, 0.0);
        k.c = vec4<f32>(dims * scale, 0.0);
        k.r0 = vec4<f32>(l0 / max(scale.x, 1e-12), 0.0);
        k.r1 = vec4<f32>(l1 / max(scale.y, 1e-12), 0.0);
        k.r2 = vec4<f32>(l2 / max(scale.z, 1e-12), 0.0);
        return k;
    }
    // Capsule, cylinder, cone: along local axis `axis`.
    let a = min(c.axis, 2u);
    var along = l1;
    var radial = max(scale.x, scale.z);
    if a == 0u {
        along = l0;
        radial = max(scale.y, scale.z);
    } else if a == 2u {
        along = l2;
        radial = max(scale.x, scale.y);
    }
    let radius = dims.x * radial;
    var half_len = dims.y * 0.5 * length(along);
    if c.kind != COLLISION_SHAPE_CAPSULE {
        // A cylinder's or cone's flat ends: the capsule's caps stop there.
        half_len = max(half_len - radius, 0.0);
    }
    let dir = along / max(length(along), 1e-12) * half_len;
    k.a = vec4<f32>(2.0, radius, 0.0, 0.0);
    k.b = vec4<f32>(centre - dir, 0.0);
    k.c = vec4<f32>(centre + dir, 0.0);
    return k;
}

// Whether the record reaches the grid [0, size] grown by the margin.
fn gather_reaches(k: Coll) -> bool {
    let m = vec3<f32>(gp.size.w);
    return k.a.x >= 0.0 && all(coll_hi(k) >= -m) && all(coll_lo(k) <= gp.size.xyz + m);
}

@compute @workgroup_size(256)
fn cs_gather(@builtin(local_invocation_index) lid: u32) {
    if lid == 0u {
        wg_base = 0u;
    }
    workgroupBarrier();
    let v = volumes[gp.band];
    let rows = arrayLength(&placed);
    let chunks = (rows + GATHER_GROUP - 1u) / GATHER_GROUP;
    for (var chunk = 0u; chunk < chunks; chunk++) {
        let row = chunk * GATHER_GROUP + lid;
        var keep = false;
        var k: Coll;
        if row < rows {
            k = gather_record(v, placed[row]);
            keep = gather_reaches(k);
        }
        // Inclusive scan of the kept flags: each kept row's slot is the count of kept rows before it.
        wg_scan[lid] = select(0u, 1u, keep);
        workgroupBarrier();
        for (var step = 1u; step < GATHER_GROUP; step = step << 1u) {
            var add = 0u;
            if lid >= step {
                add = wg_scan[lid - step];
            }
            workgroupBarrier();
            wg_scan[lid] += add;
            workgroupBarrier();
        }
        let base = wg_base;
        let slot = base + wg_scan[lid] - select(0u, 1u, keep);
        if keep && slot < gp.capacity {
            records[slot + 1u] = k;
        }
        workgroupBarrier();
        if lid == GATHER_GROUP - 1u {
            wg_base = base + wg_scan[lid];
        }
        workgroupBarrier();
    }
    if lid == 0u {
        let count = min(wg_base, gp.capacity);
        records[0] = coll_header(count);
        mask_args[0] = coll_mask_groups(count, gp.tiles);
        mask_args[1] = 1u;
        mask_args[2] = 1u;
    }
}
