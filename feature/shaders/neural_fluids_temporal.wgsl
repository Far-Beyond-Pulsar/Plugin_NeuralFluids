//!use helio_prelude
//!use frame_history

// ── Neural fluids: temporal accumulation ────────────────────────────────────────
//
// The march is jittered, so its result is blended with last frame's. A fluid medium has
// no surface: each pixel is reprojected (the frame's history contract) at the
// distance its light came from on average. The history is clipped to the
// current neighbourhood's range, so what changed is not ghosted.

struct TemporalParams {
    // The weight of the current frame.
    blend: f32,
    // 0: no usable history (the first frame, a resize).
    valid: u32,
    low_size: vec2<u32>,
}

@group(0) @binding(0) var<storage, read> cameras: array<Camera, 2>;
@group(0) @binding(1) var<uniform> params: TemporalParams;
@group(0) @binding(2) var<uniform> reprojection: HistoryReprojection;
@group(0) @binding(3) var current: texture_2d<f32>;
@group(0) @binding(4) var info: texture_2d<f32>;
@group(0) @binding(5) var history: texture_2d<f32>;
@group(0) @binding(6) var linear_samp: sampler;
@group(0) @binding(7) var out_history: texture_storage_2d<rgba16float, write>;

@compute @workgroup_size(8, 8)
fn cs_temporal(@builtin(global_invocation_id) gid: vec3<u32>) {
    if any(gid.xy >= params.low_size) { return; }
    let px = vec2<i32>(gid.xy);
    let c = textureLoad(current, px, 0);
    var result = c;
    if params.valid != 0u && reprojection.info.x != 0u {
        var low = c;
        var high = c;
        let top = vec2<i32>(params.low_size) - 1;
        for (var dy = -1; dy <= 1; dy++) {
            for (var dx = -1; dx <= 1; dx++) {
                let n = textureLoad(current, clamp(px + vec2<i32>(dx, dy), vec2<i32>(0), top), 0);
                low = min(low, n);
                high = max(high, n);
            }
        }
        let uv = (vec2<f32>(gid.xy) + 0.5) / vec2<f32>(params.low_size);
        let eye = cameras[0].position_near.xyz;
        let ndc = helio_uv_to_ndc(uv) + cameras[0].jitter_frame.xy;
        let far_point = cameras[0].view_proj_inv * vec4<f32>(ndc, 0.0, 1.0);
        let dir = normalize(far_point.xyz - far_point.w * eye);
        let world = eye + dir * textureLoad(info, px, 0).x;
        let clip = cameras[0].view_proj * vec4<f32>(world, 1.0);
        if clip.w > 0.0 {
            let raster_uv = helio_ndc_to_uv(clip.xy / clip.w);
            let previous = history_reproject(reprojection, raster_uv, clip.z / clip.w);
            // The motion of the point without the jitter's step, applied to
            // this unjittered grid: a still pixel reads itself.
            let history_uv = uv + (history_unjittered(reprojection, previous.xy) - raster_uv);
            if previous.z > 0.0 && all(history_uv >= vec2<f32>(0.0)) && all(history_uv <= vec2<f32>(1.0)) {
                let h = textureSampleLevel(history, linear_samp, history_uv, 0.0);
                result = mix(clamp(h, low, high), c, params.blend);
            }
        }
    }
    textureStore(out_history, px, result);
}
