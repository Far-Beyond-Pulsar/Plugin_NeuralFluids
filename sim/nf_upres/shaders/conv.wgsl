// 3x3x3 convolution, zero padding, channel-major [C][Z][Y][X]. One thread = one coarse cell x (NV*4) output channels.
// The group's weights are staged once per workgroup in shared memory as vec4s laid out [ci][tap][NV], so a tap costs
// one input load, NV shared loads and NV*4 FMAs. NV and MAXCIN_XN are substituted by the host.
@group(0) @binding(1) var<storage, read> wts: array<f32>;
@group(0) @binding(2) var<storage, read> src: array<f32>;
@group(0) @binding(3) var<storage, read_write> dst: array<f32>;
var<workgroup> ws: array<vec4<f32>, MAXCIN_XN>;

@compute @workgroup_size(4, 4, 4)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let OG = NV * 4u;
    let nzg = (p.cz + 3u) / 4u;
    let grp = wg.z / nzg;
    let zb = wg.z % nzg;
    let co0 = grp * OG;
    let nco = min(OG, p.cout - co0);
    let cin = p.cin;
    let wn = cin * 27u * NV;
    let wbase = p.w_off + co0 * cin * 27u;
    for (var i = li; i < wn; i += 64u) {
        let jg = i % NV;
        let t = i / NV; // ci*27 + tap
        var v = vec4<f32>(0.0);
        for (var k = 0u; k < 4u; k++) {
            let j = jg * 4u + k;
            if (j < nco) {
                v[k] = wts[wbase + j * cin * 27u + t];
            }
        }
        ws[i] = v;
    }
    workgroupBarrier();
    let x = wg.x * 4u + lid.x;
    let y = wg.y * 4u + lid.y;
    let z = zb * 4u + lid.z;
    if (x >= p.cx || y >= p.cy || z >= p.cz) { return; }
    let n = p.cx * p.cy * p.cz;
    var acc: array<vec4<f32>, NV>;
    for (var g = 0u; g < NV; g++) {
        var a = vec4<f32>(0.0);
        for (var k = 0u; k < 4u; k++) {
            if (g * 4u + k < nco) { a[k] = wts[p.b_off + co0 + g * 4u + k]; }
        }
        acc[g] = a;
    }
    for (var dz = 0u; dz < 3u; dz++) {
        let zz = i32(z) + i32(dz) - 1;
        if (zz < 0 || zz >= i32(p.cz)) { continue; }
        for (var dy = 0u; dy < 3u; dy++) {
            let yy = i32(y) + i32(dy) - 1;
            if (yy < 0 || yy >= i32(p.cy)) { continue; }
            for (var dx = 0u; dx < 3u; dx++) {
                let xx = i32(x) + i32(dx) - 1;
                if (xx < 0 || xx >= i32(p.cx)) { continue; }
                let cell = u32(xx) + p.cx * (u32(yy) + p.cy * u32(zz));
                let tap = (dz * 3u + dy) * 3u + dx;
                for (var ci = 0u; ci < cin; ci++) {
                    let v = src[ci * n + cell];
                    let wi = (ci * 27u + tap) * NV;
                    for (var g = 0u; g < NV; g++) {
                        acc[g] += v * ws[wi + g];
                    }
                }
            }
        }
    }
    let me = x + p.cx * (y + p.cy * z);
    for (var g = 0u; g < NV; g++) {
        for (var k = 0u; k < 4u; k++) {
            if (g * 4u + k < nco) {
                var a = acc[g][k];
                if (p.act != 0u && a < 0.0) { a = a * p.fa; }
                dst[(co0 + g * 4u + k) * n + me] = a;
            }
        }
    }
}
