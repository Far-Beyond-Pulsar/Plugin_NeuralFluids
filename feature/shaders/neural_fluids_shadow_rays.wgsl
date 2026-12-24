// The march's lights past the frame's meshes, by rays (`//!use
// neural_fluids_shadows` of a frame that draws no shadow maps, with
// `helio_mesh_api::RayOccluders` at group 1 and `//!use light_rays`).

// Rays a pixel takes along its way through a volume, a light: a ray costs many
// comparisons, and the frames blended after the march each take theirs
// elsewhere.
const SHADOW_STATIONS: u32 = 8u;

fn shadow_hold(steps: u32) -> u32 {
    return max((steps + SHADOW_STATIONS - 1u) / SHADOW_STATIONS, 1u);
}

// How much of `light` reaches mid-air at `p`, tinted by the glass crossed. The
// ray is as wide as the grid's pixel there, so a canopy's leaves stop their
// share of it, drawn anew every frame.
fn shadowed(light: GpuLight, p: vec3<f32>) -> vec3<f32> {
    if !light_traces_shadows(light) { return vec3<f32>(1.0); }
    let away = length(p - cameras[0].position_near.xyz);
    let width = away * 2.0 / (cameras[0].proj[1][1] * f32(g.low_size.y));
    let ray = light_shadow_ray(light, light_arrival(light, p), p, width, scene_surface_offset(p, 0.0));
    let cull = mesh_ray_cull(ray);
    if ray.t_max <= 0.0 || cull.x == 0u { return vec3<f32>(1.0); }
    let seed = helio_pcg(bitcast<u32>(p.x) ^ helio_pcg(bitcast<u32>(p.y) ^ helio_pcg(bitcast<u32>(p.z) ^ g.frame)));
    return mesh_ray_through(ray, seed, cull).through;
}
