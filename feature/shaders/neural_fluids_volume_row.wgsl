// The volume row the join writes and the march reads;
// `helio_pass_neural_fluids::NeuralFluidsVolumeRow` mirrors this layout (a test in
// the crate reads the sizes from both sources).

struct VolumeRow {
    inv0: vec4<f32>,
    inv1: vec4<f32>,
    inv2: vec4<f32>,
    enabled: u32,
    shape_key: u32,
    density: f32,
    anisotropy: f32,
    // rgb albedo, w the multiple scattering's strength.
    albedo: vec4<f32>,
    // rgb emission per metre, w the edge fade (fraction of the half extent).
    emission: vec4<f32>,
    // xyz half extents in metres, w the light intensity multiplier.
    extent: vec4<f32>,
    // The simulation's authoring (`NeuralFluidsSimRow`): read on the CPU by
    // the solvers, not by the march.
    sim_medium: vec4<f32>,
    sim_emitter: vec4<f32>,
    sim_emitter_velocity: vec4<f32>,
    sim_domain: vec4<f32>,
}