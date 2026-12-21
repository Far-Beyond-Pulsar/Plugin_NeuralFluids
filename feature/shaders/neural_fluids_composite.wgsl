//!use helio_prelude

// ── Neural fluids: composite ────────────────────────────────────────────────────
//
// `out = color * T + S`. The march's grid is coarser than the picture, so each
// pixel takes the four nearest grid samples weighted by bilinear distance and
// by how well their surface depth matches the pixel's.

struct CompositeParams {
    low_size: vec2<u32>,
    // 0 the image, 1 the scattered light alone, 2 the transmittance.
    debug_view: u32,
    _pad: u32,
}

@group(0) @binding(0) var<storage, read> cameras: array<Camera, 2>;
@group(0) @binding(1) var<uniform> params: CompositeParams;
@group(0) @binding(2) var scene_color: texture_2d<f32>;
@group(0) @binding(3) var scene_depth: texture_depth_2d;
// rgb scatter, a transmittance.
@group(0) @binding(4) var fog: texture_2d<f32>;
// y the march's surface view depth.
@group(0) @binding(5) var info: texture_2d<f32>;

struct VOut {
    @builtin(position) pos: vec4<f32>,
}

@vertex
fn vs_fullscreen(@builtin(vertex_index) vi: u32) -> VOut {
    let x = f32((vi << 1u) & 2u);
    let y = f32(vi & 2u);
    var out: VOut;
    out.pos = vec4<f32>(x * 2.0 - 1.0, 1.0 - y * 2.0, 0.0, 1.0);
    return out;
}

fn upsample(pixel: vec2<i32>, view_depth: f32) -> vec4<f32> {
    let full = vec2<f32>(textureDimensions(scene_color));
    let t = (vec2<f32>(pixel) + 0.5) / full * vec2<f32>(params.low_size) - 0.5;
    let base = floor(t);
    let f = t - base;
    let top = vec2<i32>(params.low_size) - 1;
    var sum = vec4<f32>(0.0);
    var total = 0.0;
    var nearest_depth = 1e30;
    var nearest = vec2<i32>(0);
    for (var i = 0u; i < 4u; i++) {
        let o = vec2<i32>(i32(i & 1u), i32(i >> 1u));
        let q = clamp(vec2<i32>(base) + o, vec2<i32>(0), top);
        let z = textureLoad(info, q, 0).y;
        let bilinear = select(1.0 - f.x, f.x, o.x == 1) * select(1.0 - f.y, f.y, o.y == 1);
        let match_z = clamp(1.0 - abs(z - view_depth) / (0.1 * view_depth + 0.1), 0.0, 1.0);
        let w = bilinear * match_z;
        sum += textureLoad(fog, q, 0) * w;
        total += w;
        let d = abs(z - view_depth);
        if d < nearest_depth {
            nearest_depth = d;
            nearest = q;
        }
    }
    if total > 1e-4 { return sum / total; }
    return textureLoad(fog, nearest, 0);
}

@fragment
fn fs_composite(in: VOut) -> @location(0) vec4<f32> {
    let pixel = vec2<i32>(in.pos.xy);
    let source = textureLoad(scene_color, pixel, 0);
    let depth = textureLoad(scene_depth, pixel, 0);
    // The march stores depths capped at 6e4 (a half float), sky included.
    let view_depth = select(6e4, min(helio_view_depth(cameras[0].proj, depth), 6e4), !helio_is_sky(depth));
    let medium = upsample(pixel, view_depth);
    switch params.debug_view {
        case 1u: { return vec4<f32>(medium.rgb, 1.0); }
        case 2u: { return vec4<f32>(vec3<f32>(medium.a), 1.0); }
        default: {}
    }
    return vec4<f32>(source.rgb * medium.a + medium.rgb, source.a);
}
