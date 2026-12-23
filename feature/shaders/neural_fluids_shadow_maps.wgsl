// The march's lights past their shadow maps (`//!use neural_fluids_shadows` of a
// frame that draws them, with `//!use shadow_atlas`, `//!use shadow_lookup` and
// `//!use shadow_visibility`).
@group(0) @binding(4) var<storage, read> shadow_matrices: array<LightMatrix>;
@group(0) @binding(5) var shadow_atlas: texture_depth_2d_array;
@group(0) @binding(6) var static_shadow_atlas: texture_depth_2d_array;
@group(0) @binding(7) var shadow_samp: sampler_comparison;

// Every step: a test is one comparison.
fn shadow_hold(steps: u32) -> u32 { return 1u; }

// How much of `light` reaches mid-air at `p`.
fn shadowed(light: GpuLight, p: vec3<f32>) -> vec3<f32> {
    if textureDimensions(shadow_atlas).x <= 1u { return vec3<f32>(1.0); }
    let eye = cameras[0].position_near.xyz;
    let face = shadow_map_face(light, p, eye);
    if face >= arrayLength(&shadow_matrices) { return vec3<f32>(1.0); }
    let q = shadow_map_query_point(light, face, p, 1.5, 0.02);
    let proj = shadow_project(shadow_matrices[face].mat, q);
    if !proj.valid { return vec3<f32>(1.0); }
    return vec3<f32>(shadow_map_lit(shadow_atlas, static_shadow_atlas, shadow_samp, proj.uv, face, proj.depth));
}
