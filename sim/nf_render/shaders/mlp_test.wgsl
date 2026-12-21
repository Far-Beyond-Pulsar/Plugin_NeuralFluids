@group(0) @binding(0) var<uniform> mlp: MlpWeights;
@group(0) @binding(1) var<storage, read> feats: array<f32>;
@group(0) @binding(2) var<storage, read_write> outv: array<vec2<f32>>;

@compute @workgroup_size(64)
fn cs_mlp(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if i >= arrayLength(&outv) { return; }
    var f: array<f32, 12>;
    for (var k = 0u; k < 12u; k++) { f[k] = feats[i * 12u + k]; }
    outv[i] = mlp_eval(f);
}
