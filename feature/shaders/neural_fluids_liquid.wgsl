//! Neural fluids: the liquid simulation (position-based fluids).
//!use neural_fluids_volume_row
//!
//! A liquid volume's density is a cloud of particles in its box, evolved every
//! frame by position-based fluids (Macklin & Müller 2016):
//!
//! 1. Spawn (once): the band's box fills with a jittered lattice of particles,
//!    and the rest density is summed over that lattice — no host readback of
//!    the rows, the shader reads the box from its row like the advection
//!    simulation does.
//! 2. Predict: gravity (the box's own down) advances the particles.
//! 3. Neighbour search: a uniform grid of cells of one interaction radius; each
//!    particle links into its cell's list, the walk bounded by [`MAX_NEIGHBOURS`].
//! 4. Solve: [`PBF_ITERATIONS`] passes of the density constraint (a poly6
//!    density, a spiky gradient, artificial pressure against clustering),
//!    positions projected onto the obstacles' surfaces and the box's walls
//!    between passes.
//! 5. Finalise: velocities from the position change plus XSPH viscosity, then
//!    the particles splat their mass into the band's density grid (a
//!    fixed-point i32 buffer with atomic adds, a constant-radius gather,
//!    uploaded to the texture the march reads).
//!
//! Every loop has a constant bound shared with the Rust side (`liquid.rs`
//! mirrors [`MAX_NEIGHBOURS`], [`MAX_SPLAT_RADIUS`], [`PBF_ITERATIONS`], and a
//! test reads them from these sources). Kernels are dimensionless: they take
//! `r / h`, so the solver's lengths stay in the box's metres.

const LIQUID_SHAPE_KEY: u32 = 0xfffffffdu;
const MAX_SIM_VOLUMES: u32 = 8u;
const MAX_OBSTACLES: u32 = 64u;
// The bounds the Rust side mirrors and a test reads from these sources.
const MAX_NEIGHBOURS: u32 = 64u;
const PBF_ITERATIONS: u32 = 2u;
/// The splat's radius in density voxels (a constant gather per particle).
const MAX_SPLAT_RADIUS: u32 = 2u;
/// The neighbour grid's cells per axis: the host sizes the grid arrays for
/// this many cubed, and a box finer than this merges cells (the walk stays
/// bounded however dense the medium).
const MAX_GRID_SIDE: i32 = 48;

struct LiquidParams {
    // Voxels along one side of a density band and the bands stacked along z.
    side: u32,
    bands: u32,
    // The band this dispatch solves.
    band: u32,
    // The clamped frame delta in seconds.
    dt: f32,
    // x the interaction radius in metres, y the spawn's fill (the fraction of
    // the box's width the lattice starts in; 1 fills it - a partial fill
    // releases as a break), z the XSPH viscosity (0..1), w the splat's density
    // gain per particle.
    h_visc: vec4<f32>,
    // xyz gravity in the box's local space (metres per second squared).
    gravity: vec4<f32>,
    // The particle count of this band.
    count: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

// One placed obstacle, as `neural_fluids_sim.wgsl` reads it (the same row).
struct ObstacleRow {
    inv0: vec4<f32>,
    inv1: vec4<f32>,
    inv2: vec4<f32>,
    kind: u32,
    dims_x: f32,
    dims_y: f32,
    dims_z: f32,
    softness: f32,
    strength: f32,
    _pad0: u32,
    _pad1: u32,
}

@group(0) @binding(0) var<uniform> p: LiquidParams;
@group(0) @binding(1) var<storage, read> volume_rows: array<VolumeRow>;
@group(0) @binding(2) var<storage, read> obstacles: array<ObstacleRow>;
// The band's particles: `pos_a` the current positions, `pos_b` the predicted
// ones (the solve writes `pos_a`), `vel` the velocities.
@group(0) @binding(3) var<storage, read_write> pos_a: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> pos_b: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read_write> vel: array<vec4<f32>>;
// The neighbour grid: one head per cell, one link per particle.
@group(0) @binding(6) var<storage, read_write> grid: array<atomic<i32>>;
// The band's density as it is splatted: one fixed-point f32 (scaled by 4096)
// per voxel as an atomic i32 — the device needs no float-atomic capability.
@group(0) @binding(7) var<storage, read_write> splat: array<atomic<i32>>;
// The density texture the splat uploads into.
@group(0) @binding(8) var new_density: texture_storage_3d<rgba16float, write>;
// The rest density and the lattice spacing the spawn computed.
@group(0) @binding(9) var<storage, read_write> rest_buf: array<f32>;

// ── Kernels, dimensionless in `r / h` ────────────────────────────────────────

const PI: f32 = 3.1415927;

/// Poly6's shape, normalised at h = 1 (315 / 64 pi).
fn kernel_poly6(u2: f32) -> f32 {
    if u2 >= 1.0 {
        return 0.0;
    }
    let t = 1.0 - u2;
    return (315.0 / (64.0 * PI)) * t * t * t;
}

/// The spiky gradient's shape at h = 1, a magnitude along the separation.
fn kernel_spiky(u: f32) -> f32 {
    if u >= 1.0 {
        return 0.0;
    }
    let t = 1.0 - u;
    return (45.0 / PI) * t * t;
}

// ── The box and the grid, in the box's local metres ──────────────────────────

/// The band's box: its row's half extents doubled (the local space is
/// `[0, extent]`, the walls at zero and at the extent).
fn box_ext() -> vec3<f32> {
    return 2.0 * volume_rows[p.band].extent.xyz;
}

fn interaction_radius() -> f32 {
    return max(p.h_visc.x, 1e-3);
}

fn lattice_side() -> i32 {
    // The spawn's lattice: as many particles per axis as the cube root asks.
    let n = i32(ceil(pow(f32(p.count), 1.0 / 3.0)));
    return max(n, 1);
}

fn lattice_spacing() -> f32 {
    let n = f32(lattice_side());
    let e = box_ext();
    return min(e.x, min(e.y, e.z)) / n;
}

fn grid_side() -> vec3<i32> {
    let h = interaction_radius();
    let e = box_ext();
    let cap = vec3<i32>(MAX_GRID_SIDE);
    return vec3<i32>(
        min(max(i32(ceil(e.x / h)), 1), cap.x),
        min(max(i32(ceil(e.y / h)), 1), cap.y),
        min(max(i32(ceil(e.z / h)), 1), cap.z),
    );
}

fn cell_of(local: vec3<f32>) -> vec3<i32> {
    let h = interaction_radius();
    let c = vec3<i32>(floor(local / h));
    return clamp(c, vec3<i32>(0), grid_side() - vec3<i32>(1));
}

fn cell_index(c: vec3<i32>) -> i32 {
    let n = grid_side();
    return c.x + n.x * (c.y + n.y * c.z);
}

/// Where the grid's links start: past the heads, one per cell.
fn grid_cells() -> u32 {
    let n = grid_side();
    return u32(n.x * n.y * n.z);
}

// ── Obstacles and walls, in the box's local space ────────────────────────────

/// A box-local point into the frame, then the closest surface of every placed
/// collider (positive outside).
fn sdf_all(local: vec3<f32>) -> f32 {
    let row = volume_rows[p.band];
    let q = local * 2.0 / box_ext() - vec3<f32>(1.0);
    let r0 = row.inv0.xyz * row.extent.x;
    let r1 = row.inv1.xyz * row.extent.y;
    let r2 = row.inv2.xyz * row.extent.z;
    let lc = -vec3<f32>(
        row.inv0.w * row.extent.x,
        row.inv1.w * row.extent.y,
        row.inv2.w * row.extent.z,
    );
    let pos = r0 * lc.x + r1 * lc.y + r2 * lc.z + q.x * r0 + q.y * r1 + q.z * r2;
    var d = 1e9;
    for (var o = 0u; o < MAX_OBSTACLES; o++) {
        if o >= arrayLength(&obstacles) {
            break;
        }
        let ob = obstacles[o];
        if ob.strength <= 0.0 {
            continue;
        }
        let x = vec3<f32>(
            dot(ob.inv0.xyz, pos) + ob.inv0.w,
            dot(ob.inv1.xyz, pos) + ob.inv1.w,
            dot(ob.inv2.xyz, pos) + ob.inv2.w,
        );
        let dims = vec3<f32>(ob.dims_x, ob.dims_y, ob.dims_z);
        d = min(d, shape_sdf(x, ob.kind, dims));
    }
    return d;
}

fn shape_sdf(x: vec3<f32>, kind: u32, dims: vec3<f32>) -> f32 {
    if kind == 0u {
        // Box: `dims` the half extents.
        let q = abs(x) - dims;
        return length(max(q, vec3<f32>(0.0))) + min(max(q.x, max(q.y, q.z)), 0.0);
    }
    if kind == 1u {
        // Sphere: `dims.x` the radius.
        return length(x) - dims.x;
    }
    // Round shapes run along an axis (0 X, 1 Y, 2 Z in `dims.z`).
    var axis = vec3<f32>(0.0, 1.0, 0.0);
    if dims.z > 1.5 {
        axis = vec3<f32>(0.0, 0.0, 1.0);
    } else if dims.z > 0.5 {
        axis = vec3<f32>(1.0, 0.0, 0.0);
    }
    let t = dot(x, axis);
    let radial = x - axis * t;
    let radius = max(dims.x, 0.0);
    let half_len = max(dims.y, 0.0) * 0.5;
    if kind == 2u {
        // Capsule: the segment's distance less the radius.
        let tc = clamp(t, -half_len, half_len);
        return length(radial - axis * tc) - radius;
    }
    if kind == 3u {
        // Cylinder.
        let dr = length(radial) - radius;
        let dz = abs(t) - half_len;
        return min(max(dr, dz), 0.0) + length(max(vec2<f32>(dr, dz), vec2<f32>(0.0)));
    }
    // Cone: the radius tapers linearly from the base to the tip.
    let span = max(dims.y, 1e-4);
    let taper = clamp((half_len - t) / span, 0.0, 1.0);
    let dr = length(radial) - radius * taper;
    let dz = abs(t) - half_len;
    return min(max(dr, dz), 0.0) + length(max(vec2<f32>(dr, dz), vec2<f32>(0.0)));
}

/// Push a position out of every obstacle and into the box: the walls and floor
/// hold, the top is open so a volume can be filled from above.
fn project(local: vec3<f32>) -> vec3<f32> {
    var x = local;
    for (var _pass = 0u; _pass < 2u; _pass++) {
        let d = sdf_all(x);
        if d >= 0.0 {
            break;
        }
        // Out along the surface's normal (a central difference of the SDF).
        let e = 1e-3;
        let n = vec3<f32>(
            sdf_all(x + vec3<f32>(e, 0.0, 0.0)) - sdf_all(x - vec3<f32>(e, 0.0, 0.0)),
            sdf_all(x + vec3<f32>(0.0, e, 0.0)) - sdf_all(x - vec3<f32>(0.0, e, 0.0)),
            sdf_all(x + vec3<f32>(0.0, 0.0, e)) - sdf_all(x - vec3<f32>(0.0, 0.0, e)),
        );
        let len = max(length(n), 1e-6);
        x += (n / len) * (-d + 1e-4);
    }
    return clamp(x, vec3<f32>(0.0), box_ext());
}

// ── The steps ────────────────────────────────────────────────────────────────

@compute @workgroup_size(64)
fn cs_liquid_spawn(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if i >= p.count {
        return;
    }
    // The jittered lattice: one particle per lattice site, broken up enough
    // that a perfect cube does not ride its own symmetry.
    let n = i32(lattice_side());
    let ix = i32(i) % n;
    let iy = (i32(i) / n) % n;
    let iz = i32(i) / (n * n);
    let s = lattice_spacing();
    let jitter = vec3<f32>(
        hash3(vec3<f32>(f32(i), 1.0, 7.0)) - 0.5,
        hash3(vec3<f32>(f32(i), 3.0, 11.0)) - 0.5,
        hash3(vec3<f32>(f32(i), 5.0, 13.0)) - 0.5,
    );
    let local = (vec3<f32>(f32(ix), f32(iy), f32(iz)) + 0.5 + jitter * 0.6) * s;
    // A partial fill releases as a break: the lattice starts in the box's
    // first `fill` fraction of its width.
    if f32(ix) / f32(n) >= p.h_visc.y {
        pos_a[i] = vec4<f32>(0.0, -1.0, 0.0, 0.0);
        pos_b[i] = pos_a[i];
        vel[i] = vec4<f32>(0.0);
        return;
    }
    pos_a[i] = vec4<f32>(clamp(local, vec3<f32>(0.0), box_ext()), 0.0);
    pos_b[i] = pos_a[i];
    vel[i] = vec4<f32>(0.0);
}

/// Empties the neighbour grid before a build (every head starts unlinked).
@compute @workgroup_size(64)
fn cs_liquid_clear_grid(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    let n = grid_side();
    let cells = u32(n.x * n.y * n.z);
    if i >= cells {
        return;
    }
    atomicStore(&grid[i], -1);
}

@compute @workgroup_size(64)
fn cs_liquid_rest(@builtin(global_invocation_id) gid: vec3<u32>) {
    if gid.x != 0 {
        return;
    }
    // The rest density: the kernel summed over the spawn's lattice around one
    // site, so a settled liquid sits at the constraint's zero.
    let s = lattice_spacing();
    let h = interaction_radius();
    let k = i32(ceil(h / s));
    var rho = 0.0;
    for (var z = -k; z <= k; z++) {
        for (var y = -k; y <= k; y++) {
            for (var x = -k; x <= k; x++) {
                let d = vec3<f32>(f32(x), f32(y), f32(z)) * s;
                let u = length(d) / h;
                rho += kernel_poly6(u * u);
            }
        }
    }
    rest_buf[0] = s;
    rest_buf[1] = rho;
}

fn hash3(p: vec3<f32>) -> f32 {
    let q = fract(vec3<f32>(dot(p, vec3<f32>(127.1, 311.7, 74.7))));
    return fract(sin(q.x * 78.233 + q.y * 12.9198 + q.z * 269.5) * 43758.5453);
}

@compute @workgroup_size(64)
fn cs_liquid_predict(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if i >= p.count || pos_a[i].y < 0.0 {
        // A particle parked outside the box (a partial fill's spare sites)
        // takes no part in the simulation.
        return;
    }
    // Gravity is the world's down through the row's transform, in the box's
    // metres: the row maps frame points into its normalised cube, so a frame
    // vector scales by the half extents per axis.
    let row = volume_rows[p.band];
    let g = vec3<f32>(0.0, -9.81, 0.0);
    let gb = vec3<f32>(
        dot(row.inv0.xyz, g) * row.extent.x,
        dot(row.inv1.xyz, g) * row.extent.y,
        dot(row.inv2.xyz, g) * row.extent.z,
    );
    let v = vel[i].xyz + gb * p.dt;
    vel[i] = vec4<f32>(v, 0.0);
    pos_b[i] = vec4<f32>(pos_a[i].xyz + v * p.dt, 0.0);
}

@compute @workgroup_size(64)
fn cs_liquid_build(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if i >= p.count || pos_b[i].y < 0.0 {
        return;
    }
    let idx = cell_index(cell_of(pos_b[i].xyz));
    atomicStore(&grid[grid_cells() + i], atomicExchange(&grid[idx], i32(i)));
}

@compute @workgroup_size(64)
fn cs_liquid_solve(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if i >= p.count || pos_b[i].y < 0.0 {
        return;
    }
    let h = interaction_radius();
    let pi = pos_b[i].xyz;
    let c0 = cell_of(pi);
    // The density and the constraint's gradient sum over the neighbour cells.
    var rho = 0.0;
    var grad = vec3<f32>(0.0);
    var seen = 0u;
    for (var dz = -1; dz <= 1; dz++) {
        for (var dy = -1; dy <= 1; dy++) {
            for (var dx = -1; dx <= 1; dx++) {
                let c = c0 + vec3<i32>(dx, dy, dz);
                var j = atomicLoad(&grid[cell_index(c)]);
                while j >= 0 && seen < MAX_NEIGHBOURS {
                    let k = u32(j);
                    let d = pi - pos_b[k].xyz;
                    let r = length(d);
                    let u = r / h;
                    if u < 1.0 {
                        rho += kernel_poly6(u * u);
                        grad += (d / max(r, 1e-6)) * kernel_spiky(u);
                        seen++;
                    }
                    j = atomicLoad(&grid[grid_cells() + k]);
                }
                if seen >= MAX_NEIGHBOURS {
                    break;
                }
            }
            if seen >= MAX_NEIGHBOURS {
                break;
            }
        }
        if seen >= MAX_NEIGHBOURS {
            break;
        }
    }
    // The constraint rho / rest - 1 with artificial pressure, and the
    // correction along the gradient sum (both neighbours' lambdas approximate
    // this particle's: one dispatch per iteration keeps it simple and stable).
    let rest = max(rest_buf[1], 1e-6);
    let lambda = -(rho / rest - 1.0) / (dot(grad, grad) / (rest * rest) + 1e-3);
    var delta = vec3<f32>(0.0);
    seen = 0u;
    for (var dz = -1; dz <= 1; dz++) {
        for (var dy = -1; dy <= 1; dy++) {
            for (var dx = -1; dx <= 1; dx++) {
                let c = c0 + vec3<i32>(dx, dy, dz);
                var j = atomicLoad(&grid[cell_index(c)]);
                while j >= 0 && seen < MAX_NEIGHBOURS {
                    let k = u32(j);
                    if k != i {
                        let d = pi - pos_b[k].xyz;
                        let r = length(d);
                        let u = r / h;
                        if u < 1.0 {
                            delta += (d / max(r, 1e-6)) * kernel_spiky(u);
                            seen++;
                        }
                    }
                    j = atomicLoad(&grid[grid_cells() + k]);
                }
                if seen >= MAX_NEIGHBOURS {
                    break;
                }
            }
            if seen >= MAX_NEIGHBOURS {
                break;
            }
        }
        if seen >= MAX_NEIGHBOURS {
            break;
        }
    }
    pos_a[i] = vec4<f32>(project(pi + h * delta * (2.0 * lambda / rest)), 0.0);
}

@compute @workgroup_size(64)
fn cs_liquid_finalise(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if i >= p.count || pos_a[i].y < 0.0 {
        return;
    }
    // Velocity from the position change, then XSPH viscosity against the
    // neighbours' velocities.
    let v = (pos_a[i].xyz - pos_b[i].xyz) / max(p.dt, 1e-6);
    let h = interaction_radius();
    var visc = vec3<f32>(0.0);
    var seen = 0u;
    let c0 = cell_of(pos_a[i].xyz);
    for (var dz = -1; dz <= 1; dz++) {
        for (var dy = -1; dy <= 1; dy++) {
            for (var dx = -1; dx <= 1; dx++) {
                let c = c0 + vec3<i32>(dx, dy, dz);
                var j = atomicLoad(&grid[cell_index(c)]);
                while j >= 0 && seen < MAX_NEIGHBOURS {
                    let k = u32(j);
                    if k != i {
                        let u = length(pos_a[i].xyz - pos_a[k].xyz) / h;
                        if u < 1.0 {
                            visc += (vel[k].xyz - v) * kernel_poly6(u * u);
                            seen++;
                        }
                    }
                    j = atomicLoad(&grid[grid_cells() + k]);
                }
                if seen >= MAX_NEIGHBOURS {
                    break;
                }
            }
            if seen >= MAX_NEIGHBOURS {
                break;
            }
        }
        if seen >= MAX_NEIGHBOURS {
            break;
        }
    }
    vel[i] = vec4<f32>(v + p.h_visc.z * visc, 0.0);
}

@compute @workgroup_size(64)
fn cs_liquid_clear(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    let total = p.side * p.side * p.side;
    if i >= total {
        return;
    }
    let base = p.band * total;
    atomicStore(&splat[base + i], 0i);
}

@compute @workgroup_size(64)
fn cs_liquid_splat(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if i >= p.count || pos_a[i].y < 0.0 {
        return;
    }
    // The particle's mass into the constant-radius block of voxels around it.
    let local = pos_a[i].xyz;
    let side = i32(p.side);
    let cell = box_ext() / vec3<f32>(f32(side));
    let centre = local / cell;
    let r = i32(MAX_SPLAT_RADIUS);
    let lo = clamp(vec3<i32>(floor(centre)) - vec3<i32>(r), vec3<i32>(0), vec3<i32>(side - 1));
    let hi = clamp(vec3<i32>(floor(centre)) + vec3<i32>(r), vec3<i32>(0), vec3<i32>(side - 1));
    let gain = p.h_visc.w;
    let base = i32(p.band) * side * side * side;
    for (var z = lo.z; z <= hi.z; z++) {
        for (var y = lo.y; y <= hi.y; y++) {
            for (var x = lo.x; x <= hi.x; x++) {
                let q = (vec3<f32>(f32(x), f32(y), f32(z)) + 0.5) * cell;
                let d = length(q - local) / max(cell.x, max(cell.y, cell.z));
                if d <= f32(r) {
                    let w = 1.0 - d / f32(r + 1);
                    let mass = (w * w * gain * 4096.0 + 0.5);
                    atomicAdd(&splat[base + x + side * (y + side * z)], i32(mass));
                }
            }
        }
    }
}

@compute @workgroup_size(4, 4, 4)
fn cs_liquid_upload(@builtin(global_invocation_id) gid: vec3<u32>) {
    let total = p.bands * p.side;
    if any(gid.xy >= vec2<u32>(p.side)) || gid.z >= total {
        return;
    }
    let band = gid.z / p.side;
    let row = volume_rows[band];
    if row.shape_key != LIQUID_SHAPE_KEY || row.enabled == 0u {
        // Not this pass's band: `cs_simulate` owns it (fog advects, disabled
        // and preset bands hold no density).
        return;
    }
    let base = band * p.side * p.side * p.side;
    let vz = gid.z % p.side;
    let rho = clamp(f32(atomicLoad(&splat[base + gid.x + p.side * (gid.y + p.side * vz)])) / 4096.0, 0.0, 1.0);
    textureStore(new_density, vec3<i32>(i32(gid.x), i32(gid.y), i32(gid.z)), vec4<f32>(rho, 0.0, 0.0, 1.0));
}