// The volumes' density: which texture a volume reads, and its value at a point
// of the volume. For a shader that reads the volume rows
// (`//!use neural_fluids_volume_row`) and binds what the density pass
// publishes: `density_frame` (`DensityFrame`), `density_atlas` (the shapes),
// `sim_density` (the simulated volumes' bands), both 3D textures, and
// `linear_samp`, a clamping linear sampler.

const MAX_VOLUMES: u32 = 64u;
const MAX_SHAPES: u32 = 8u;
// Simulated volumes: the shape key a simulated volume's row carries, and the
// bands of the simulation's density texture (a volume's band is its row).
const SIMULATED_SHAPE_KEY: u32 = 0xfffffffeu;
const LIQUID_SHAPE_KEY: u32 = 0xfffffffdu;
const MAX_SIM_VOLUMES: u32 = 8u;
const NONE: u32 = 0xffffffffu;
const NO_BAND: u32 = 0xfffffffeu;

struct DensityFrame {
    // The atlas slots' shape keys (0: the slot holds nothing), four a vec4.
    slot_keys: array<vec4<u32>, 2>,
    // Voxels along one side of a slot, and the slots stacked along z.
    atlas_side: u32,
    atlas_slots: u32,
    // The simulation's voxels per side and bands stacked along z (0: none).
    sim_side: u32,
    sim_bands: u32,
}

fn slot_of(key: u32) -> u32 {
    for (var i = 0u; i < MAX_SHAPES; i++) {
        if density_frame.slot_keys[i / 4u][i % 4u] == key { return i; }
    }
    return NONE;
}

// A volume's density at `uvw` (0..1) and mip `level`; 0 outside. A simulated
// volume reads its band of the simulation's texture (`band`, the row index);
// any other reads its shape's atlas slot. Both stack their slices along z, so
// z is kept half a texel inside its own slice.
fn shape_at(slot: u32, band: u32, uvw: vec3<f32>, level: f32) -> f32 {
    if any(uvw < vec3<f32>(0.0)) || any(uvw > vec3<f32>(1.0)) { return 0.0; }
    let simulated = band != NO_BAND;
    let side = select(density_frame.atlas_side, density_frame.sim_side, simulated);
    let texels = max(f32(side) / exp2(level), 1.0);
    let half = 0.5 / texels;
    if simulated {
        let bands = max(density_frame.sim_bands, 1u);
        let z = (f32(band) + clamp(uvw.z, half, 1.0 - half)) / f32(bands);
        return textureSampleLevel(sim_density, linear_samp, vec3<f32>(uvw.xy, z), level).r;
    }
    let z = (f32(slot) + clamp(uvw.z, half, 1.0 - half)) / f32(density_frame.atlas_slots);
    return textureSampleLevel(density_atlas, linear_samp, vec3<f32>(uvw.xy, z), level).r;
}

// A frame point in the volume's [0, 1]^3.
fn volume_uvw(v: VolumeRow, p: vec3<f32>) -> vec3<f32> {
    let u = vec3<f32>(dot(v.inv0.xyz, p) + v.inv0.w, dot(v.inv1.xyz, p) + v.inv1.w, dot(v.inv2.xyz, p) + v.inv2.w);
    return u * 0.5 + 0.5;
}

// A frame vector as a uvw offset.
fn volume_uvw_vector(v: VolumeRow, d: vec3<f32>) -> vec3<f32> {
    return 0.5 * vec3<f32>(dot(v.inv0.xyz, d), dot(v.inv1.xyz, d), dot(v.inv2.xyz, d));
}

fn edge_weight(v: VolumeRow, uvw: vec3<f32>) -> f32 {
    let edge = v.emission.w;
    if edge <= 0.0 { return 1.0; }
    let inside = vec3<f32>(1.0) - abs(uvw * 2.0 - 1.0);
    return smoothstep(0.0, edge, min(inside.x, min(inside.y, inside.z)));
}

// The ray's [enter, exit] in the volume, clipped to [t_min, t_max]; x >= y: none.
fn volume_interval(v: VolumeRow, o: vec3<f32>, d: vec3<f32>, t_min: f32, t_max: f32) -> vec2<f32> {
    let b = volume_uvw(v, o) * 2.0 - 1.0;
    let a = volume_uvw_vector(v, d) * 2.0;
    var lo = t_min;
    var hi = t_max;
    for (var i = 0u; i < 3u; i++) {
        if abs(a[i]) < 1e-9 {
            if abs(b[i]) >= 1.0 { return vec2<f32>(1.0, 0.0); }
        } else {
            let t1 = (-1.0 - b[i]) / a[i];
            let t2 = (1.0 - b[i]) / a[i];
            lo = max(lo, min(t1, t2));
            hi = min(hi, max(t1, t2));
        }
    }
    return vec2<f32>(lo, hi);
}

// Where the volume in row `index` reads its density.
struct DensitySource {
    slot: u32,
    band: u32,
    found: bool,
}

fn density_source(v: VolumeRow, index: u32) -> DensitySource {
    if v.shape_key == SIMULATED_SHAPE_KEY || v.shape_key == LIQUID_SHAPE_KEY {
        // A simulated or liquid volume's density is its band of the
        // simulation's texture; beyond the bands there is no medium.
        return DensitySource(NONE, index, index < MAX_SIM_VOLUMES);
    }
    let slot = slot_of(v.shape_key);
    return DensitySource(slot, NO_BAND, slot != NONE);
}

fn volume_centre_radius(row: VolumeRow) -> vec4<f32> {
    // inv = diag(1/half) R^T, so R^T's rows are the inverse rows times half.
    let r0 = row.inv0.xyz * row.extent.x;
    let r1 = row.inv1.xyz * row.extent.y;
    let r2 = row.inv2.xyz * row.extent.z;
    let local = -vec3<f32>(row.inv0.w * row.extent.x, row.inv1.w * row.extent.y, row.inv2.w * row.extent.z);
    let centre = r0 * local.x + r1 * local.y + r2 * local.z;
    return vec4<f32>(centre, length(row.extent.xyz));
}
