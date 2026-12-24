//!use frame_hash
//!use frame_ray_stream
//!use frame_surface
//!use frame_ray_surface
//!use frame_ray_medium
//!use frame_ray_medium_track
//!use neural_fluids_volume_row
//!use neural_fluids_density
// The volumes on the frame's ray streams: where a ray meets a volume's medium
// (`frame_ray_medium`). Every volume draws for itself and the nearest is
// taken, which is a draw from their sum. A volume that only glows (no
// extinction) is never met.

@group(0) @binding(0) var<storage, read> header: RayStreamHeader;
@group(0) @binding(1) var<storage, read> rays: array<SceneRay>;
@group(0) @binding(2) var<storage, read_write> hits: array<SceneHit>;
@group(0) @binding(3) var<storage, read_write> surfaces: array<SceneSurface>;
@group(0) @binding(4) var<storage, read> volume_rows: array<VolumeRow>;
@group(0) @binding(5) var<uniform> density_frame: DensityFrame;
@group(0) @binding(6) var density_atlas: texture_3d<f32>;
@group(0) @binding(7) var sim_density: texture_3d<f32>;
@group(0) @binding(8) var linear_samp: sampler;
// x: this tracer's id.
@group(0) @binding(9) var<uniform> tracer: vec4<u32>;

// The densest a simulated volume's band holds (`sim::GAS_MAX`).
const SIM_DENSEST: f32 = 16.0;

// The volume being walked.
var<private> walked: VolumeRow;
var<private> walked_source: DensitySource;

fn medium_extinction(p: vec3<f32>) -> f32 {
    let uvw = volume_uvw(walked, p);
    return shape_at(walked_source.slot, walked_source.band, uvw, 0.0) * edge_weight(walked, uvw) * walked.density;
}

struct VolumeMeeting {
    t: f32,
    row: u32,
}

// The nearest volume medium `ray` meets before `end` (t below 0: none).
fn volume_met(ray: SceneRay, end: f32, any_will_do: bool) -> VolumeMeeting {
    var met = VolumeMeeting(-1.0, 0u);
    var reach = end;
    let seed = medium_seed(ray, tracer.x);
    for (var i = 0u; i < min(arrayLength(&volume_rows), MAX_VOLUMES); i++) {
        walked = volume_rows[i];
        if walked.enabled == 0u || !(walked.density > 0.0) { continue; }
        walked_source = density_source(walked, i);
        if !walked_source.found { continue; }
        let span = volume_interval(walked, ray.origin, ray.dir, 0.0, reach);
        if span.x >= span.y { continue; }
        let peak = select(1.0, SIM_DENSEST, walked_source.band != NO_BAND);
        let t = medium_track(ray, span.x, span.y, walked.density * peak, frame_hash(seed ^ i));
        if t < 0.0 { continue; }
        reach = t;
        met = VolumeMeeting(t, i);
        if any_will_do { break; }
    }
    return met;
}

@compute @workgroup_size(RAY_STREAM_GROUP)
fn trace_nearest(@builtin(global_invocation_id) id: vec3<u32>) {
    let row = ray_stream_row(id);
    if row >= header.count { return; }
    let ray = rays[row];
    if ray.t_max <= 0.0 { return; }
    let met = volume_met(ray, scene_hit_reach(ray, hits[row]), false);
    if met.t < 0.0 { return; }
    let v = volume_rows[met.row];
    hits[row] = scene_nearest(tracer.x, met.t, false, 0u, 0u, 0u);
    // The march's medium: emission is per metre where the shape is densest.
    surfaces[row] = scene_medium_pack(SceneMedium(
        clamp(v.albedo.rgb, vec3<f32>(0.0), vec3<f32>(1.0)),
        clamp(v.anisotropy, -0.85, 0.85),
        v.emission.rgb / v.density,
    ));
}

@compute @workgroup_size(RAY_STREAM_GROUP)
fn trace_occlusion(@builtin(global_invocation_id) id: vec3<u32>) {
    let row = ray_stream_row(id);
    if row >= header.count { return; }
    let ray = rays[row];
    // Stopped already.
    if ray.t_max <= 0.0 || hits[row].t > 0.0 { return; }
    let met = volume_met(ray, ray.t_max, true);
    if met.t >= 0.0 { hits[row] = scene_occlusion_at(hits[row], vec3<f32>(0.0), met.t); }
}
