// Liquid field construction: particles splatted with fixed-point atomics (poly6 kernel),
// or a signed distance grid copied in, then the brick maxima used to skip empty space.
//
// Two reconstructions of the particle surface (`kern.w` = 0 selects the first):
//  * density: the normalised kernel density, iso-surface at a fraction of the rest density (the original path).
//  * mean position (`kern.w` = r0 in metres, Zhu-Bridson style): every cell gets the kernel-weighted mean particle
//    position xbar, and the field is r0 - |c - xbar| (positive inside, iso 0). A flat sheet of particles gives a
//    flat surface (the mean lies in the sheet, so lattice bumps average out), a thin sheet keeps a thickness of about
//    2 r0 instead of vanishing, a lone particle is a sphere of radius r0. An optional narrow-band blur follows.
//
// Field buffer layout (3 * cells f32): [0, n) the field the march reads, [n, 2n) kernel-weighted particle speed (m/s),
// [2n, 3n) kernel density normalised to the packed rest density (aeration: low = thin, spray, foam).
// Accumulator layout (u32 atomics, 9 * cells): weight, 4 species weights, 3 signed offsets (xbar), speed.

struct LiqParams {
    origin: vec4<f32>,   // box origin, w: cell size h
    dims: vec4<u32>,     // gx, gy, gz, particle count
    kern: vec4<f32>,     // x: kernel radius R, y: 1/rest density, z: fixed-point scale, w: r0 (0 = density field)
    brick: vec4<u32>,    // bx, by, bz, stride (threads per row of the 2D dispatch)
    extra: vec4<f32>,    // x: 1 when the sdf binding holds particle velocities (vec4 per particle), y: blur strength, z: mirror flags
    hi: vec4<f32>,       // xyz: the far corner of the box (walls the mirror images reflect about)
}
@group(0) @binding(0) var<uniform> lp: LiqParams;
@group(0) @binding(1) var<storage, read> particles: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> acc: array<atomic<u32>>;
@group(0) @binding(3) var<storage, read_write> field: array<f32>;
@group(0) @binding(4) var<storage, read_write> spec: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read_write> bricks: array<f32>;
@group(0) @binding(6) var<storage, read> sdf: array<f32>;

fn cells() -> u32 { return lp.dims.x * lp.dims.y * lp.dims.z; }

@compute @workgroup_size(64)
fn cs_clear(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x + gid.y * lp.brick.w;
    if i >= cells() * 9u { return; }
    atomicStore(&acc[i], 0u);
}

fn sadd(idx: u32, v: f32, scale: f32) {
    let q = i32(round(v * scale));
    if q != 0 { atomicAdd(&acc[idx], bitcast<u32>(q)); }
}

fn splat_at(rel: vec3<f32>, species: u32, speed: f32) {
    let h = lp.origin.w;
    let R = lp.kern.x;
    let c = rel / h - 0.5;
    let r = R / h;
    let lo = vec3<i32>(ceil(c - r));
    let hi = vec3<i32>(floor(c + r));
    let dims = vec3<i32>(lp.dims.xyz);
    let n = cells();
    let zb = lp.kern.w > 0.0;
    for (var z = max(lo.z, 0); z <= min(hi.z, dims.z - 1); z++) {
        for (var y = max(lo.y, 0); y <= min(hi.y, dims.y - 1); y++) {
            for (var x = max(lo.x, 0); x <= min(hi.x, dims.x - 1); x++) {
                let d = (vec3<f32>(f32(x), f32(y), f32(z)) + 0.5) * h - rel;   // cell - particle
                let q = dot(d, d) / (R * R);
                if q >= 1.0 { continue; }
                let w = (1.0 - q) * (1.0 - q) * (1.0 - q);
                let fx = u32(w * lp.kern.z + 0.5);
                if fx == 0u { continue; }
                let ci = u32(x) + lp.dims.x * (u32(y) + lp.dims.y * u32(z));
                atomicAdd(&acc[ci], fx);
                atomicAdd(&acc[(1u + species) * n + ci], fx);
                if zb {
                    let s = w * lp.kern.z;
                    sadd(5u * n + ci, -d.x / R, s);
                    sadd(6u * n + ci, -d.y / R, s);
                    sadd(7u * n + ci, -d.z / R, s);
                }
                if speed > 0.0 {
                    atomicAdd(&acc[8u * n + ci], u32(w * speed * (lp.kern.z * 0.125) + 0.5));
                }
            }
        }
    }
}

@compute @workgroup_size(64)
fn cs_splat(@builtin(global_invocation_id) gid: vec3<u32>) {
    let pi = gid.x + gid.y * lp.brick.w;
    if pi >= lp.dims.w { return; }
    let pr = particles[pi];
    if pr.w < 0.0 { return; }
    let rel = pr.xyz - lp.origin.xyz;
    let species = u32(clamp(round(pr.w), 0.0, 3.0));
    var speed = 0.0;
    if lp.extra.x > 0.5 {
        speed = length(vec3<f32>(sdf[4u * pi], sdf[4u * pi + 1u], sdf[4u * pi + 2u]));
    }
    splat_at(rel, species, speed);
    // Mirror images across closed walls, so liquid meets a wall with a flat surface instead of a cut field.
    let flags = u32(lp.extra.z);
    if flags != 0u {
        let R = lp.kern.x;
        let top = lp.hi.xyz - lp.origin.xyz;
        for (var m = 1u; m < 27u; m++) {
            var img = rel;
            var ok = true;
            var mm = m;
            for (var a = 0u; a < 3u; a++) {
                let o = mm % 3u;
                mm /= 3u;
                if o == 1u {
                    if (flags & (1u << (2u * a))) != 0u && rel[a] < R { img[a] = -rel[a]; } else { ok = false; }
                } else if o == 2u {
                    if (flags & (2u << (2u * a))) != 0u && top[a] - rel[a] < R { img[a] = 2.0 * top[a] - rel[a]; } else { ok = false; }
                }
            }
            if ok { splat_at(img, species, speed); }
        }
    }
}

@compute @workgroup_size(64)
fn cs_convert(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x + gid.y * lp.brick.w;
    let n = cells();
    if i >= n { return; }
    let inv = 1.0 / lp.kern.z;
    let wsum = f32(atomicLoad(&acc[i])) * inv;
    if lp.kern.w > 0.0 {
        // mean-position field
        let R = lp.kern.x;
        var f = lp.kern.w - R;
        if wsum > 1e-6 {
            let m = vec3<f32>(
                f32(bitcast<i32>(atomicLoad(&acc[5u * n + i]))),
                f32(bitcast<i32>(atomicLoad(&acc[6u * n + i]))),
                f32(bitcast<i32>(atomicLoad(&acc[7u * n + i])))) * inv / wsum;   // (xbar - c) / R
            f = lp.kern.w - min(length(m), 1.0) * R;
        }
        field[i] = f;
    } else {
        field[i] = wsum * lp.kern.y;
    }
    field[n + i] = f32(atomicLoad(&acc[8u * n + i])) * 8.0 * inv / max(wsum, 1e-6);
    field[2u * n + i] = wsum * lp.kern.y;
    spec[i] = vec4<f32>(f32(atomicLoad(&acc[n + i])), f32(atomicLoad(&acc[2u * n + i])),
        f32(atomicLoad(&acc[3u * n + i])), f32(atomicLoad(&acc[4u * n + i]))) * inv;
}

fn fld(c: vec3<i32>) -> f32 {
    let d = vec3<i32>(lp.dims.xyz);
    let cc = vec3<u32>(clamp(c, vec3<i32>(0), d - 1));
    return field[cc.x + lp.dims.x * (cc.y + lp.dims.y * cc.z)];
}

// One blur sweep of the field inside the narrow band (|f| < 2 r0): field -> acc (as f32 bits).
@compute @workgroup_size(64)
fn cs_smooth(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x + gid.y * lp.brick.w;
    if i >= cells() { return; }
    let c = vec3<i32>(i32(i % lp.dims.x), i32((i / lp.dims.x) % lp.dims.y), i32(i / (lp.dims.x * lp.dims.y)));
    let f0 = field[i];
    var out = f0;
    if abs(f0) < 2.0 * lp.kern.w {
        let a = fld(c + vec3<i32>(1, 0, 0)) + fld(c - vec3<i32>(1, 0, 0)) + fld(c + vec3<i32>(0, 1, 0)) + fld(c - vec3<i32>(0, 1, 0))
              + fld(c + vec3<i32>(0, 0, 1)) + fld(c - vec3<i32>(0, 0, 1));
        out = mix(f0, a / 6.0, lp.extra.y);
    }
    atomicStore(&acc[i], bitcast<u32>(out));
}

@compute @workgroup_size(64)
fn cs_smooth_back(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x + gid.y * lp.brick.w;
    if i >= cells() { return; }
    field[i] = bitcast<f32>(atomicLoad(&acc[i]));
}

@compute @workgroup_size(64)
fn cs_sdf(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x + gid.y * lp.brick.w;
    let n = cells();
    if i >= n { return; }
    field[i] = -sdf[i];
    field[n + i] = 0.0;
    field[2u * n + i] = 1.0;
    spec[i] = vec4<f32>(1.0, 0.0, 0.0, 0.0);
}

@compute @workgroup_size(64)
fn cs_bricks(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x + gid.y * lp.brick.w;
    let nb = lp.brick.x * lp.brick.y * lp.brick.z;
    if i >= nb { return; }
    let bx = i % lp.brick.x;
    let by = (i / lp.brick.x) % lp.brick.y;
    let bz = i / (lp.brick.x * lp.brick.y);
    let base = vec3<i32>(i32(bx), i32(by), i32(bz)) * 4 - 1;
    let dims = vec3<i32>(lp.dims.xyz);
    var m = -1e30;
    for (var z = 0; z < 6; z++) {
        for (var y = 0; y < 6; y++) {
            for (var x = 0; x < 6; x++) {
                let c = clamp(base + vec3<i32>(x, y, z), vec3<i32>(0), dims - 1);
                m = max(m, field[u32(c.x) + lp.dims.x * (u32(c.y) + lp.dims.y * u32(c.z))]);
            }
        }
    }
    bricks[i] = m;
}
