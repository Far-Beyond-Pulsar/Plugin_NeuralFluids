// Input tensor: ch0 coarse density, ch1 coarse solid fraction (from the fine solid mask), ch2..4 velocity / scale.
@group(0) @binding(1) var<storage, read> dens: array<f32>;
@group(0) @binding(2) var<storage, read> solid: array<u32>;
@group(0) @binding(3) var<storage, read> vel: array<f32>;
@group(0) @binding(4) var<storage, read_write> outp: array<f32>;

@compute @workgroup_size(4, 4, 4)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
    if (g.x >= p.cx || g.y >= p.cy || g.z >= p.cz) { return; }
    let n = p.cx * p.cy * p.cz;
    let me = g.x + p.cx * (g.y + p.cy * g.z);
    outp[me] = dens[me];
    var sf = 0.0;
    if ((p.flags & 1u) != 0u) {
        let r = p.r;
        let fx = p.cx * r;
        let fy = p.cy * r;
        var s = 0.0;
        for (var sz = 0u; sz < r; sz++) {
            for (var sy = 0u; sy < r; sy++) {
                for (var sx = 0u; sx < r; sx++) {
                    s += f32(solid[(g.x * r + sx) + fx * ((g.y * r + sy) + fy * (g.z * r + sz))] != 0u);
                }
            }
        }
        sf = s / f32(r * r * r);
    }
    outp[n + me] = sf;
    if ((p.flags & 2u) != 0u) {
        for (var a = 0u; a < 3u; a++) {
            outp[(2u + a) * n + me] = vel[a * n + me] / p.fa;
        }
    }
}
