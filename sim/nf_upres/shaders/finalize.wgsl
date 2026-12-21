// Per coarse cell: Catmull-Rom baseline of its r^3 children, shifted to the exact coarse mean, plus the network's
// zero-mean residual (head channel k = (sz*r+sy)*r+sx), then clamp / solid mask / multiplicative renormalisation so the
// children's mean is exactly the coarse value.
@group(0) @binding(1) var<storage, read> inp: array<f32>;
@group(0) @binding(2) var<storage, read> head: array<f32>;
@group(0) @binding(3) var<storage, read> solid: array<u32>;
@group(0) @binding(4) var<storage, read_write> outp: array<f32>;

fn cr(t: f32) -> vec4<f32> {
    let t2 = t * t;
    let t3 = t2 * t;
    return vec4<f32>(0.5 * (-t3 + 2.0 * t2 - t), 0.5 * (3.0 * t3 - 5.0 * t2 + 2.0), 0.5 * (-3.0 * t3 + 4.0 * t2 + t), 0.5 * (t3 - t2));
}

var<workgroup> tile: array<f32, 512>;

@compute @workgroup_size(4, 4, 4)
fn main(@builtin(global_invocation_id) g: vec3<u32>, @builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    // stage the 8^3 neighbourhood (4^3 cells + 2 halo each side, edge replicate) of the coarse density
    for (var i = li; i < 512u; i += 64u) {
        let tz = i / 64u;
        let ty = (i / 8u) % 8u;
        let tx = i % 8u;
        let gx = u32(clamp(i32(wg.x * 4u + tx) - 2, 0, i32(p.cx) - 1));
        let gy = u32(clamp(i32(wg.y * 4u + ty) - 2, 0, i32(p.cy) - 1));
        let gz = u32(clamp(i32(wg.z * 4u + tz) - 2, 0, i32(p.cz) - 1));
        tile[i] = inp[gx + p.cx * (gy + p.cy * gz)];
    }
    workgroupBarrier();
    if (g.x >= p.cx || g.y >= p.cy || g.z >= p.cz) { return; }
    let n = p.cx * p.cy * p.cz;
    let r = p.r;
    let r3 = r * r * r;
    let me = g.x + p.cx * (g.y + p.cy * g.z);
    let c = inp[me];
    var v: array<f32, 64>;
    var mean_b = 0.0;
    var mean_h = 0.0;
    for (var sz = 0u; sz < r; sz++) {
        let oz = (f32(sz) + 0.5) / f32(r) - 0.5;
        let flz = floor(oz);
        let wz = cr(oz - flz);
        let bz = i32(flz) - 1 + 2; // index of first tap inside the 5-window
        for (var sy = 0u; sy < r; sy++) {
            let oy = (f32(sy) + 0.5) / f32(r) - 0.5;
            let fly = floor(oy);
            let wy = cr(oy - fly);
            let by = i32(fly) - 1 + 2;
            for (var sx = 0u; sx < r; sx++) {
                let ox = (f32(sx) + 0.5) / f32(r) - 0.5;
                let flx = floor(ox);
                let wx = cr(ox - flx);
                let bx = i32(flx) - 1 + 2;
                var b = 0.0;
                for (var kz = 0; kz < 4; kz++) {
                    for (var ky = 0; ky < 4; ky++) {
                        let w2 = wz[kz] * wy[ky];
                        let row = (i32(lid.z) + bz + kz) * 64 + (i32(lid.y) + by + ky) * 8 + i32(lid.x) + bx;
                        b += w2 * (wx.x * tile[row] + wx.y * tile[row + 1] + wx.z * tile[row + 2] + wx.w * tile[row + 3]);
                    }
                }
                let k = (sz * r + sy) * r + sx;
                v[k] = b;
                mean_b += b;
                mean_h += head[k * n + me];
            }
        }
    }
    mean_b = mean_b / f32(r3);
    mean_h = mean_h / f32(r3);
    let shift = c - mean_b;
    let fx = p.cx * r;
    let fy = p.cy * r;
    var s = 0.0;
    var free = 0u;
    for (var k = 0u; k < r3; k++) {
        let sz = k / (r * r);
        let sy = (k / r) % r;
        let sx = k % r;
        let fi = (g.x * r + sx) + fx * ((g.y * r + sy) + fy * (g.z * r + sz));
        var val = v[k] + shift + head[k * n + me] - mean_h;
        if ((p.flags & 1u) != 0u && solid[fi] != 0u) {
            val = 0.0;
        } else {
            free += 1u;
            val = max(val, 0.0);
            s += val;
        }
        v[k] = val;
    }
    let target_sum = max(c, 0.0) * f32(r3);
    var kmul = 0.0;
    var add = 0.0;
    if (s > 1e-30) {
        kmul = target_sum / s;
    } else if (free > 0u && target_sum > 0.0) {
        add = target_sum / f32(free);
    }
    for (var k = 0u; k < r3; k++) {
        let sz = k / (r * r);
        let sy = (k / r) % r;
        let sx = k % r;
        let fi = (g.x * r + sx) + fx * ((g.y * r + sy) + fy * (g.z * r + sz));
        var o = v[k] * kmul;
        if (s <= 1e-30 && add > 0.0) {
            if (!((p.flags & 1u) != 0u && solid[fi] != 0u)) { o = add; }
        }
        outp[fi] = o;
    }
}
