// Volume preparation: the user's extinction (and colour or species) buffers become
// the renderer's own level-0 grid, then a box-filtered mip pyramid, and the peak.

struct PrepParams {
    dims: vec4<u32>,        // nx, ny, nz, stride (threads per row of the 2D dispatch)
    mode: vec4<u32>,        // x: has extinction source, y: colour mode (0 none/uniform, 1 per cell, 2 species)
    scale: vec4<f32>,       // x: extinction multiplier
    spec: array<vec4<f32>, 8>, // per species: (extinction,0,0,0), (albedo rgb,0)
}

@group(0) @binding(0) var<uniform> pp: PrepParams;
@group(0) @binding(1) var<storage, read> src_ext: array<f32>;
@group(0) @binding(2) var<storage, read> src_col: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> ext: array<f32>;
@group(0) @binding(4) var<storage, read_write> col: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read_write> peak: array<atomic<u32>>;

@compute @workgroup_size(64)
fn cs_prep(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x + gid.y * pp.dims.w;
    let n = pp.dims.x * pp.dims.y * pp.dims.z;
    if i >= n { return; }
    var e = 0.0;
    var c = vec3<f32>(0.0);
    if pp.mode.y == 2u {
        let f = src_col[i];
        for (var k = 0u; k < 4u; k++) {
            let fk = max(f[k], 0.0);
            let ek = fk * pp.spec[2u * k].x;
            e += ek;
            c += ek * pp.spec[2u * k + 1u].xyz;
        }
    } else {
        if pp.mode.x != 0u { e = max(src_ext[i], 0.0); }
        if pp.mode.y == 1u { c = clamp(src_col[i].xyz, vec3<f32>(0.0), vec3<f32>(1.0)) * e; }
    }
    e = e * pp.scale.x;
    c = c * pp.scale.x;
    if !(e == e) || e > 1e6 { e = 0.0; c = vec3<f32>(0.0); }
    ext[i] = e;
    col[i] = vec4<f32>(c, 0.0);
    atomicMax(&peak[0], bitcast<u32>(e));
}

struct MipParams {
    src_dims: vec4<u32>,   // dims, w: src offset
    dst_dims: vec4<u32>,   // dims, w: dst offset
    stride: vec4<u32>,
}
@group(0) @binding(0) var<uniform> mp: MipParams;
@group(0) @binding(1) var<storage, read_write> mip: array<f32>;

@compute @workgroup_size(64)
fn cs_mip(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x + gid.y * mp.stride.x;
    let n = mp.dst_dims.x * mp.dst_dims.y * mp.dst_dims.z;
    if i >= n { return; }
    let x = i % mp.dst_dims.x;
    let y = (i / mp.dst_dims.x) % mp.dst_dims.y;
    let z = i / (mp.dst_dims.x * mp.dst_dims.y);
    var sum = 0.0;
    for (var k = 0u; k < 8u; k++) {
        let sx = min(2u * x + (k & 1u), mp.src_dims.x - 1u);
        let sy = min(2u * y + ((k >> 1u) & 1u), mp.src_dims.y - 1u);
        let sz = min(2u * z + ((k >> 2u) & 1u), mp.src_dims.z - 1u);
        sum += mip[mp.src_dims.w + sx + mp.src_dims.x * (sy + mp.src_dims.y * sz)];
    }
    mip[mp.dst_dims.w + i] = sum * 0.125;
}
