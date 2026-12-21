// A simulated or liquid volume's band of the density texture the march reads
// (`sim_density`, bands stacked along z like the shape atlas): the solver's
// per-cell density (a gas's extinction `sum_k c_k extinction_k`, a liquid's
// normalised particle density) resampled to the band's cubic side with
// cell-centred trilinear filtering. The solver's grid follows the box's
// proportions, so each axis maps [0, 1] of the box to its own cell count.
// Mode 1 empties the band (a volume whose solver is not ready, or gone).

struct BandParams {
    // xyz the solver's cells per axis, w the band (the volume's row index).
    dims: vec4<u32>,
    // The band's texels per side.
    side: u32,
    // 0: resample `field`; 1: write zero.
    mode: u32,
    // `clamp(value * scale, 0, max_value)`.
    scale: f32,
    max_value: f32,
}

@group(0) @binding(0) var<uniform> p: BandParams;
@group(0) @binding(1) var<storage, read> field: array<f32>;
@group(0) @binding(2) var band: texture_storage_3d<rgba16float, write>;

fn cell(c: vec3<i32>) -> f32 {
    let d = vec3<i32>(p.dims.xyz);
    let q = clamp(c, vec3<i32>(0), d - vec3<i32>(1));
    return field[u32(q.x + d.x * (q.y + d.y * q.z))];
}

@compute @workgroup_size(4, 4, 4)
fn cs_band(@builtin(global_invocation_id) id: vec3<u32>) {
    if any(id >= vec3<u32>(p.side)) { return; }
    var v = 0.0;
    if p.mode == 0u {
        let g = (vec3<f32>(id) + 0.5) / f32(p.side) * vec3<f32>(p.dims.xyz) - 0.5;
        let lo = floor(g);
        let f = g - lo;
        let b = vec3<i32>(lo);
        let x00 = mix(cell(b), cell(b + vec3<i32>(1, 0, 0)), f.x);
        let x10 = mix(cell(b + vec3<i32>(0, 1, 0)), cell(b + vec3<i32>(1, 1, 0)), f.x);
        let x01 = mix(cell(b + vec3<i32>(0, 0, 1)), cell(b + vec3<i32>(1, 0, 1)), f.x);
        let x11 = mix(cell(b + vec3<i32>(0, 1, 1)), cell(b + vec3<i32>(1, 1, 1)), f.x);
        let s = mix(mix(x00, x10, f.y), mix(x01, x11, f.y), f.z);
        v = clamp(s * p.scale, 0.0, p.max_value);
    }
    textureStore(band, vec3<u32>(id.x, id.y, id.z + p.dims.w * p.side), vec4<f32>(v, 0.0, 0.0, 0.0));
}
