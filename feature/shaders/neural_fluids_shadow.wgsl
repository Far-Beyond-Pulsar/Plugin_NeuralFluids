//!use helio_prelude
//!use neural_fluids_volume_row
//!use neural_fluids_density
//!use sun_transmittance
//!use sun_transmittance_writer
// The volumes' shadow: each drawn into the low part of the frame's sun
// transmittance (`density.rs`), as what covers its box seen from the sun, and
// for each texel where its medium begins and ends along the light and its
// optical depth.

@group(0) @binding(0) var<storage, read> cameras: array<Camera, 2>;
@group(0) @binding(1) var<storage, read> volume_rows: array<VolumeRow>;
@group(0) @binding(2) var<uniform> density_frame: DensityFrame;
@group(0) @binding(3) var density_atlas: texture_3d<f32>;
@group(0) @binding(4) var sim_density: texture_3d<f32>;
@group(0) @binding(5) var linear_samp: sampler;
@group(0) @binding(6) var<uniform> sun_transmittance_frame: SunTransmittanceFrame;
// Declared for the shared lookup, which this module never calls.
@group(0) @binding(7) var sun_transmittance_map: texture_2d<f32>;

// 0 the near cascade, 1 the far one.
override CASCADE: u32 = 0u;
// Samples through a volume: a step of a box 128 voxels across is four voxels,
// read from the mip of that size.
const STEPS: u32 = 32u;

struct Cast {
    @builtin(position) clip: vec4<f32>,
    @location(0) at: vec2<f32>,
    @location(1) @interpolate(flat) row: u32,
}

fn cascade_of() -> vec4<f32> {
    if CASCADE == 0u { return sun_transmittance_frame.low.near; }
    return sun_transmittance_frame.low.far;
}

@vertex
fn vs_cast(@builtin(vertex_index) vertex: u32, @builtin(instance_index) row: u32) -> Cast {
    var out = Cast(vec4<f32>(2.0, 2.0, 0.0, 1.0), vec2<f32>(0.0), row);
    let maps = sun_transmittance_frame.low;
    if maps.right.w < 0.5 || row >= arrayLength(&volume_rows) { return out; }
    let v = volume_rows[row];
    if v.enabled == 0u || !(v.density > 0.0) { return out; }
    // The box's rectangle in the cascade: the reach of its three axes.
    let cascade = cascade_of();
    let centre = sun_low_position(maps, cascade, volume_centre_radius(v).xyz - cameras[0].position_near.xyz).xy;
    let ax = v.inv0.xyz * (v.extent.x * v.extent.x);
    let ay = v.inv1.xyz * (v.extent.y * v.extent.y);
    let az = v.inv2.xyz * (v.extent.z * v.extent.z);
    let reach = vec2<f32>(
        abs(dot(ax, maps.right.xyz)) + abs(dot(ay, maps.right.xyz)) + abs(dot(az, maps.right.xyz)),
        abs(dot(ax, maps.up.xyz)) + abs(dot(ay, maps.up.xyz)) + abs(dot(az, maps.up.xyz)),
    ) * (0.001 / cascade.w);
    let corner = vec2<f32>(f32(vertex & 1u), f32(vertex >> 1u)) * 2.0 - 1.0;
    // A texel more, so the reader's filter fades to nothing at the edge.
    out.at = centre + corner * (reach + 2.0 / maps.forward.w);
    out.clip = vec4<f32>(out.at, 0.5, 1.0);
    return out;
}

@fragment
fn fs_cast(in: Cast) -> @location(0) vec4<f32> {
    let maps = sun_transmittance_frame.low;
    let cascade = cascade_of();
    let v = volume_rows[in.row];
    let source = density_source(v, in.row);
    if !source.found { discard; }
    let origin = cameras[0].position_near.xyz + sun_low_point(maps, cascade, in.at);
    let light = maps.forward.xyz;
    let span = volume_interval(v, origin, light, -1e5, 1e5);
    if span.x >= span.y { discard; }
    let dt = (span.y - span.x) / f32(STEPS);
    // The mip whose voxels are as large as a step or a texel.
    let side = 2.0 * max(v.extent.x, max(v.extent.y, v.extent.z));
    let voxels = f32(select(density_frame.atlas_side, density_frame.sim_side, source.band != NO_BAND));
    let footprint = max(dt, 2000.0 * cascade.w / maps.forward.w);
    let level = clamp(log2(max(footprint * voxels / side, 1.0)), 0.0, 6.0);
    var depth = 0.0;
    var begin = span.y;
    var end = span.x;
    for (var i = 0u; i < STEPS; i++) {
        let t = span.x + (f32(i) + 0.5) * dt;
        let uvw = volume_uvw(v, origin + light * t);
        let taken = shape_at(source.slot, source.band, uvw, level) * edge_weight(v, uvw) * v.density * dt;
        if taken <= 1e-5 { continue; }
        begin = min(begin, t - 0.5 * dt);
        end = t + 0.5 * dt;
        depth += taken;
    }
    if depth <= 0.0 { discard; }
    return sun_low_texel(begin, end, depth);
}
