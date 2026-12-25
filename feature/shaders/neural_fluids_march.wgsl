//!use helio_prelude
//!use frame_media
//!use frame_air_light
//!use frame_sky
//!use light_list
//!use shadow_atlas
//!use shadow_lookup
//!use shadow_visibility
//!use neural_fluids_shadows
//!use neural_fluids_mlp
//!use neural_fluids_volume_row
//!use neural_fluids_density
//!use sun_transmittance

// ── Neural fluids: resolve and march ────────────────────────────────────────────
//
// Bounded volumes of participating medium (it dims what is behind it, `color * T + S`).
// The density is a shape in a 3D atlas; the sun's single scattering is
// analytic (shadow maps, the volume's own transmittance toward the sun and
// what the atmosphere and the frame's other media take from it) and
// its multiple scattering comes from the frozen network, which sees the same
// twelve probes it was trained on: it works in units of the volume's largest
// side, so a cube reads exactly as in training. Point and spot lights give
// single scattering only (the network was trained on one distant light). What
// arrives from all sides (the sky, the scene's bounce) is the frame's
// `air_light`, dimmed by what the volume absorbs of it on the way in
// (`surroundings_reaching`).
//
// Every loop has a constant bound.

const MAX_PIXEL_VOLUMES: u32 = 4u;
const MAX_VOLUME_LIGHTS: u32 = 4u;
const MAX_STEPS: u32 = 128u;
const MAX_LIGHT_SCAN: u32 = 256u;
const NEAR_METRES: f32 = 0.05;
const OPAQUE: f32 = 0.005;

struct NeuralFluidsGlobals {
    low_size: vec2<u32>,
    full_size: vec2<u32>,
    frame: u32,
    steps: u32,
    // Steps between evaluations of the network (1: every step).
    ms_interval: u32,
    local_lights: u32,
}

struct Resolved {
    sun_count: u32,
    sun: u32,
    _p0: u32,
    _p1: u32,
    vol_light_count: array<u32, 64>,
    vol_lights: array<u32, 256>,
}

@group(0) @binding(0) var<storage, read> cameras: array<Camera, 2>;
@group(0) @binding(1) var<uniform> g: NeuralFluidsGlobals;
@group(0) @binding(2) var<uniform> mlp: MlpWeights;
@group(0) @binding(3) var<storage, read> lights: array<GpuLight>;
// 4 to 7: the shadow maps, where they cut the lights (`shadowed`).
@group(0) @binding(8) var scene_depth: texture_depth_2d;
@group(0) @binding(9) var<storage, read> volume_rows: array<VolumeRow>;
@group(0) @binding(10) var<storage, read_write> resolved: Resolved;
@group(0) @binding(11) var density_atlas: texture_3d<f32>;
@group(0) @binding(12) var linear_samp: sampler;
@group(0) @binding(13) var out_scatter: texture_storage_2d<rgba16float, write>;
// x the in-scatter weighted mean distance, y the surface's (`MediaLayer::info`).
@group(0) @binding(14) var out_info: texture_storage_2d<rgba16float, write>;
// The simulated volumes' density (`neural_fluids_density.wgsl`, as 11, 12, 17).
@group(0) @binding(15) var sim_density: texture_3d<f32>;
// The light the air holds from all sides, one dark cell without any.
@group(0) @binding(16) var air_light: texture_3d<f32>;
@group(0) @binding(17) var<uniform> density_frame: DensityFrame;
// What the frame's other media take from the sun.
@group(0) @binding(18) var sun_transmittance_map: texture_2d<f32>;
@group(0) @binding(19) var<uniform> sun_transmittance_frame: SunTransmittanceFrame;
@group(0) @binding(20) var<uniform> sky_frame: SkyFrame;

// ── Resolve: the sun, and each volume's local lights ─────────────────────────

@compute @workgroup_size(64)
fn cs_resolve(@builtin(local_invocation_index) lid: u32) {
    let scan = min(arrayLength(&lights), MAX_LIGHT_SCAN);
    if lid == 0u {
        var count = 0u;
        var first = NONE;
        for (var i = 0u; i < MAX_LIGHT_SCAN; i++) {
            if i >= scan { break; }
            if light_is_sun(lights[i]) {
                if first == NONE { first = i; }
                count++;
            }
        }
        resolved.sun_count = min(count, 1u);
        resolved.sun = first;
    }
    var count = 0u;
    if lid < arrayLength(&volume_rows) {
        let row = volume_rows[lid];
        if row.enabled != 0u && g.local_lights != 0u {
            let sphere = volume_centre_radius(row);
            for (var i = 0u; i < MAX_LIGHT_SCAN; i++) {
                if i >= scan { break; }
                let l = lights[i];
                let local = l.light_type == LIGHT_POINT || l.light_type == LIGHT_SPOT;
                if local && l.color_intensity.w > 0.0 && count < MAX_VOLUME_LIGHTS
                    && distance(l.position_range.xyz, sphere.xyz) <= l.position_range.w + sphere.w {
                    resolved.vol_lights[lid * MAX_VOLUME_LIGHTS + count] = i;
                    count++;
                }
            }
        }
    }
    resolved.vol_light_count[lid] = count;
}

// ── The volume in units of its largest side (the network's space) ────────────

struct Probes {
    // Light direction and two perpendiculars, as uvw offsets per unit.
    wi: vec3<f32>,
    a0: vec3<f32>,
    a1: vec3<f32>,
    // Extinction per unit of length (the network's sigma_t).
    sigma_t: f32,
}

fn probes_for(v: VolumeRow, to_light: vec3<f32>) -> Probes {
    let side = 2.0 * max(v.extent.x, max(v.extent.y, v.extent.z));
    let helper = select(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 1.0, 0.0), abs(to_light.y) < 0.9);
    let a0 = normalize(cross(to_light, helper));
    let a1 = normalize(cross(to_light, a0));
    var p: Probes;
    p.wi = volume_uvw_vector(v, to_light * side);
    p.a0 = volume_uvw_vector(v, a0 * side);
    p.a1 = volume_uvw_vector(v, a1 * side);
    p.sigma_t = v.density * side;
    return p;
}

// Distance from `uvw` to the box's side along `d` (a uvw offset per unit).
fn exit_units(uvw: vec3<f32>, d: vec3<f32>) -> f32 {
    var t = 1e9;
    for (var i = 0u; i < 3u; i++) {
        if d[i] > 1e-7 {
            t = min(t, (1.0 - uvw[i]) / d[i]);
        } else if d[i] < -1e-7 {
            t = min(t, -uvw[i] / d[i]);
        }
    }
    return max(select(t, 0.0, t > 1e8), 0.0);
}

// The light the volume itself lets through from the sun to `uvw` (four coarse probes).
fn self_transmittance(slot: u32, band: u32, p: Probes, uvw: vec3<f32>) -> f32 {
    let reach = exit_units(uvw, p.wi);
    if reach <= 1e-5 { return 1.0; }
    let seg = reach * 0.25;
    let tau = shape_at(slot, band, uvw + p.wi * (seg * 0.5), 1.0)
        + shape_at(slot, band, uvw + p.wi * (seg * 1.5), 2.0)
        + shape_at(slot, band, uvw + p.wi * (seg * 2.5), 2.0)
        + shape_at(slot, band, uvw + p.wi * (seg * 3.5), 3.0);
    return exp(-min(tau * p.sigma_t * seg, 60.0));
}

// The share of an even light around the volume that reaches `uvw`: four wide
// cones (a tetrahedron's directions), each of three coarse probes, longer and
// coarser the farther out. What a medium scatters is not lost to an even
// light, only what it absorbs, so the way out counts as much shorter the
// higher the albedo `alpha`: the similarity relation's
// sqrt((1 - alpha) (1 - alpha g)) (van de Hulst), 0 for a medium that absorbs
// nothing, which under an even light looks like that light.
fn surroundings_reaching(slot: u32, band: u32, p: Probes, uvw: vec3<f32>, alpha: f32, g_aniso: f32) -> f32 {
    let absorbed = sqrt(max((1.0 - alpha) * (1.0 - alpha * g_aniso), 0.0)) * p.sigma_t;
    if absorbed <= 1e-4 { return 1.0; }
    let inside = clamp(uvw, vec3<f32>(0.0), vec3<f32>(1.0));
    var sum = 0.0;
    for (var k = 0u; k < 4u; k++) {
        let turn = vec3<f32>(select(1.0, -1.0, k == 1u || k == 2u), select(1.0, -1.0, k == 1u || k == 3u),
            select(1.0, -1.0, k == 2u || k == 3u)) * 0.57735027;
        let d = p.wi * turn.x + p.a0 * turn.y + p.a1 * turn.z;
        let reach = exit_units(inside, d);
        var from_here = 0.0;
        var to = 0.1;
        var depth = 0.0;
        for (var j = 0u; j < 3u; j++) {
            // The part of the probe's stretch inside the box.
            let part = clamp(reach - from_here, 0.0, to - from_here);
            depth += part * shape_at(slot, band, inside + d * (from_here + 0.5 * part), 3.0 + f32(j));
            from_here = to;
            to *= 3.0;
        }
        sum += exp(-min(depth * absorbed, 60.0));
    }
    return sum / 4.0;
}

// What the atmosphere leaves of the sun on its way to `at`, by channel: what
// surfaces take (`light_air` in the lights' `light_incidence`), so a volume and
// the ground under it are lit by one sun. 1 for a sun of another space
// (`light_space`) and without an atmosphere.
fn sun_air(sun: GpuLight, at: vec3<f32>, to_sun: vec3<f32>) -> vec3<f32> {
    if light_space(sun) != 0u { return vec3<f32>(1.0); }
    return sky_transmittance_towards(sky_frame, (at - cameras[0].position_near.xyz) * 0.001, to_sun);
}

// What the frame's other media let through of the sun (toward it `to_sun`)
// to the frame point `at`, inside the volume at `uvw`: the clouds at the
// point itself, the media in the scene where the light enters the volume,
// since what the volume takes itself is `self_transmittance`'s.
fn other_media_let_through(v: VolumeRow, p: Probes, at: vec3<f32>, uvw: vec3<f32>, to_sun: vec3<f32>) -> f32 {
    let here = at - cameras[0].position_near.xyz;
    var share = 1.0;
    if sun_transmittance_is_of(sun_transmittance_frame.high, to_sun) { share *= sun_transmittance_high(here); }
    if sun_transmittance_is_of(sun_transmittance_frame.low, to_sun) {
        let side = 2.0 * max(v.extent.x, max(v.extent.y, v.extent.z));
        share *= sun_transmittance_low(here + to_sun * (exit_units(uvw, p.wi) * side));
    }
    return share;
}

// The network's twelve inputs (`weights` mirrors them in its tests): four
// light-ward transmittances, two ambient-occlusion shells, then the local
// density, albedo, extinction, anisotropy, phase angle and near-field step.
fn encode_inputs(slot: u32, band: u32, p: Probes, uvw: vec3<f32>, rho: f32, alpha: f32, g_aniso: f32, cos_phase: f32) -> array<f32, 12> {
    var f: array<f32, 12>;
    let reach = exit_units(uvw, p.wi);
    let d = vec4<f32>(min(0.05, reach), min(0.2, reach), min(0.8, reach), min(2.4, reach));
    f[0] = exp(-shape_at(slot, band, uvw + p.wi * d.x, 0.0) * p.sigma_t * d.x);
    f[1] = exp(-shape_at(slot, band, uvw + p.wi * d.y, 1.0) * p.sigma_t * d.y);
    f[2] = exp(-shape_at(slot, band, uvw + p.wi * d.z, 2.0) * p.sigma_t * d.z);
    f[3] = exp(-shape_at(slot, band, uvw + p.wi * d.w, 3.0) * p.sigma_t * d.w);
    let box_low = vec3<f32>(0.0);
    let box_high = vec3<f32>(1.0);
    let ao0 = 0.5 * (shape_at(slot, band, clamp(uvw + p.a0 * 0.12, box_low, box_high), 4.0)
        + shape_at(slot, band, clamp(uvw - p.a0 * 0.12, box_low, box_high), 4.0));
    f[4] = exp(-ao0 * p.sigma_t * 0.12);
    let ao1 = 0.5 * (shape_at(slot, band, clamp(uvw + p.a1 * 0.32, box_low, box_high), 5.0)
        + shape_at(slot, band, clamp(uvw - p.a1 * 0.32, box_low, box_high), 5.0));
    f[5] = exp(-ao1 * p.sigma_t * 0.32);
    f[6] = log(1.0 + rho * p.sigma_t);
    f[7] = alpha;
    f[8] = log(1.0 + p.sigma_t);
    f[9] = clamp(g_aniso, -0.85, 0.85);
    f[10] = clamp(cos_phase, -1.0, 1.0);
    let tau = p.sigma_t * rho * 0.05;
    f[11] = tau / (1.0 + tau);
    return f;
}

// ── March ────────────────────────────────────────────────────────────────────

struct Ray {
    // The unjittered screen position.
    uv: vec2<f32>,
    origin: vec3<f32>,
    dir: vec3<f32>,
    scatter: vec3<f32>,
    transmittance: f32,
    weighted_t: f32,
    weight: f32,
}

var<private> ray: Ray;

fn luminance(c: vec3<f32>) -> f32 {
    return dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
}

fn march_volume(index: u32, t0: f32, t1: f32, jitter: f32) {
    let v = volume_rows[index];
    let source = density_source(v, index);
    if !source.found { return; }
    let slot = source.slot;
    let band = source.band;
    let steps = clamp(g.steps, 8u, MAX_STEPS);
    let dt = (t1 - t0) / f32(steps);
    if dt <= 0.0 { return; }

    let albedo = clamp(v.albedo.rgb, vec3<f32>(0.0), vec3<f32>(1.0));
    let alpha = clamp(luminance(albedo), 0.0, 1.0);
    let aniso = clamp(v.anisotropy, -0.85, 0.85);
    let intensity = v.extent.w;
    let has_sun = resolved.sun_count != 0u;
    var sun: GpuLight;
    var to_sun = vec3<f32>(0.0, 1.0, 0.0);
    var sun_radiance = vec3<f32>(0.0);
    // Between the view ray and the way to the sun: 1 with the sun ahead.
    var sun_cosine = 0.0;
    var sun_phase = 0.0;
    var p: Probes;
    if has_sun {
        sun = lights[resolved.sun];
        // The air changes over kilometres: once for the ray's whole stretch.
        let middle = ray.origin + ray.dir * (0.5 * (t0 + t1));
        let arrival = light_arrival(sun, middle);
        to_sun = arrival.L;
        sun_radiance = arrival.radiance * sun_air(sun, middle, to_sun) * intensity;
        sun_cosine = dot(ray.dir, to_sun);
        sun_phase = helio_hg_phase(sun_cosine, aniso);
    }
    p = probes_for(v, to_sun);
    let lamps = min(resolved.vol_light_count[index], MAX_VOLUME_LIGHTS);
    let interval = max(g.ms_interval, 1u);
    var ms = vec2<f32>(0.0);
    var ms_valid = false;
    var since = 0u;
    // The surroundings' light is read and the lights' shadows are tested once
    // every `hold` steps, in the middle of them; which steps those are is the
    // pixel's and the frame's own.
    let hold = shadow_hold(steps);
    let lead = min(u32(fract(jitter * 61.0) * f32(hold)), hold - 1u);
    var station = NONE;
    var station_pos = vec3<f32>(0.0);
    var sun_tested = false;
    var sun_visible = vec3<f32>(0.0);
    var surroundings = vec3<f32>(0.0);
    let depth_per_metre = dot(ray.dir, normalize(cameras[0].forward_far.xyz));
    var lamps_tested = 0u;
    var lamp_visible: array<vec3<f32>, 4>;

    for (var i = 0u; i < MAX_STEPS; i++) {
        if i >= steps || ray.transmittance < OPAQUE { break; }
        let t = t0 + (f32(i) + jitter) * dt;
        let pos = ray.origin + ray.dir * t;
        let uvw = volume_uvw(v, pos);
        let rho = shape_at(slot, band, uvw, 0.0) * edge_weight(v, uvw);
        since++;
        if rho <= 0.0 { continue; }
        let sigma = rho * v.density;
        let keep = exp(-min(sigma * dt, 60.0));
        // What this step takes from the ray, and so scatters or emits.
        let taken = ray.transmittance * (1.0 - keep);

        if station != (i + lead) / hold {
            station = (i + lead) / hold;
            let middle = f32(station * hold) - f32(lead) + 0.5 * f32(hold - 1u);
            station_pos = ray.origin + ray.dir * clamp(t0 + (middle + jitter) * dt, t0, t1);
            sun_tested = false;
            lamps_tested = 0u;
            let station_t = dot(station_pos - ray.origin, ray.dir);
            surroundings = air_light_at(air_light, linear_samp, ray.uv, station_t * depth_per_metre)
                * surroundings_reaching(slot, band, p, volume_uvw(v, station_pos), alpha, aniso);
        }

        var light = albedo * surroundings * intensity;
        if has_sun {
            if !sun_tested {
                sun_tested = true;
                sun_visible = shadowed(sun, station_pos);
                if any(sun_visible > vec3<f32>(0.0)) {
                    sun_visible *= other_media_let_through(v, p, station_pos, volume_uvw(v, station_pos), to_sun);
                }
            }
            let visible = sun_visible;
            if any(visible > vec3<f32>(0.0)) {
                light += albedo * sun_radiance * visible * (sun_phase * self_transmittance(slot, band, p, uvw));
                if v.albedo.w > 0.0 && alpha > 1e-5 && taken > 1e-6 {
                    if !ms_valid || since >= interval {
                        ms = mlp_eval(encode_inputs(slot, band, p, uvw, rho, alpha, aniso, sun_cosine));
                        ms_valid = true;
                        since = 0u;
                    }
                    light += (albedo * ms.x + albedo * albedo * ms.y) * sun_radiance * visible * v.albedo.w;
                }
            }
        }
        for (var k = 0u; k < MAX_VOLUME_LIGHTS; k++) {
            if k >= lamps { break; }
            let l = lights[resolved.vol_lights[index * MAX_VOLUME_LIGHTS + k]];
            let arrival = light_arrival(l, pos);
            if max(arrival.radiance.x, max(arrival.radiance.y, arrival.radiance.z)) <= 0.0 { continue; }
            let phase = helio_hg_phase(dot(ray.dir, arrival.L), aniso);
            if (lamps_tested & (1u << k)) == 0u {
                lamps_tested |= 1u << k;
                lamp_visible[k] = shadowed(l, station_pos);
            }
            light += albedo * arrival.radiance * lamp_visible[k] * (intensity * phase);
        }
        // Emission is per metre: what is emitted over the step, less what the
        // rest of the step takes of it.
        let depth = sigma * dt;
        let let_out = select(1.0 - 0.5 * depth, (1.0 - keep) / depth, depth > 1e-3);
        let emitted = v.emission.rgb * (ray.transmittance * rho * dt * let_out);
        let add = light * taken + emitted;
        ray.scatter += add;
        let lum = luminance(add) + 1e-6 * taken;
        ray.weight += lum;
        ray.weighted_t += lum * t;
        ray.transmittance *= keep;
    }
}

// Interleaved gradient noise advanced by the golden ratio each frame.
fn pixel_noise(px: vec2<u32>) -> f32 {
    let ign = fract(52.9829189 * fract(dot(vec2<f32>(px), vec2<f32>(0.06711056, 0.00583715))));
    return fract(ign + 0.61803398875 * f32(g.frame % 64u));
}

@compute @workgroup_size(8, 8)
fn cs_march(@builtin(global_invocation_id) gid: vec3<u32>) {
    if any(gid.xy >= g.low_size) { return; }
    let uv = (vec2<f32>(gid.xy) + 0.5) / vec2<f32>(g.low_size);
    let full = vec2<u32>(min(uv * vec2<f32>(g.full_size), vec2<f32>(g.full_size) - 1.0));
    let raw_depth = textureLoad(scene_depth, vec2<i32>(full), 0);
    let sky = helio_is_sky(raw_depth);
    let eye = cameras[0].position_near.xyz;
    let ndc = helio_uv_to_ndc(uv) + cameras[0].jitter_frame.xy;
    let far_point = cameras[0].view_proj_inv * vec4<f32>(ndc, 0.0, 1.0);
    ray.uv = uv;
    ray.origin = eye;
    ray.dir = normalize(far_point.xyz - far_point.w * eye);
    ray.scatter = vec3<f32>(0.0);
    ray.transmittance = 1.0;
    ray.weighted_t = 0.0;
    ray.weight = 0.0;
    var t_surface = 1e30;
    if !sky {
        let world = helio_world_from_depth(cameras[0].view_proj_inv, (vec2<f32>(full) + 0.5) / vec2<f32>(g.full_size), raw_depth);
        t_surface = length(world - eye);
    }

    // The volumes the ray crosses, nearest entry first, at most MAX_PIXEL_VOLUMES.
    var count = 0u;
    var idx: array<u32, 4>;
    var lo: array<f32, 4>;
    var hi: array<f32, 4>;
    let rows = min(arrayLength(&volume_rows), MAX_VOLUMES);
    for (var v = 0u; v < MAX_VOLUMES; v++) {
        if v >= rows { break; }
        let row = volume_rows[v];
        if row.enabled == 0u { continue; }
        let span = volume_interval(row, eye, ray.dir, NEAR_METRES, t_surface);
        if span.x >= span.y { continue; }
        var at = count;
        for (var k = 0u; k < MAX_PIXEL_VOLUMES; k++) {
            if k >= count { break; }
            if span.x < lo[k] { at = k; break; }
        }
        if at >= MAX_PIXEL_VOLUMES { continue; }
        count = min(count + 1u, MAX_PIXEL_VOLUMES);
        for (var k = count - 1u; k > at; k--) {
            idx[k] = idx[k - 1u];
            lo[k] = lo[k - 1u];
            hi[k] = hi[k - 1u];
        }
        idx[at] = v;
        lo[at] = span.x;
        hi[at] = span.y;
    }
    let jitter = pixel_noise(gid.xy);
    for (var j = 0u; j < MAX_PIXEL_VOLUMES; j++) {
        if j >= count { break; }
        march_volume(idx[j], lo[j], hi[j], fract(jitter + 0.37 * f32(j)));
    }

    var mean_t = min(t_surface, 1e4);
    if ray.weight > 1e-12 { mean_t = ray.weighted_t / ray.weight; }
    let ok = (ray.scatter == ray.scatter) & (abs(ray.scatter) < vec3<f32>(60000.0));
    let scatter = select(vec3<f32>(0.0), ray.scatter, ok);
    textureStore(out_scatter, vec2<i32>(gid.xy), vec4<f32>(scatter, 1.0 - ray.transmittance));
    textureStore(out_info, vec2<i32>(gid.xy), vec4<f32>(mean_t, min(t_surface, MEDIA_LAYER_FAR), 0.0, 0.0));
}
