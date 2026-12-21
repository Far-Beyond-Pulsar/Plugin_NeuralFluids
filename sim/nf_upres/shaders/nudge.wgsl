// Relax the low-frequency content of a fine simulation toward a coarse one, on the GPU, in the solver's own buffers.
//   density: hi.x += alpha * upsample(coarse.x - boxfilter(hi.x))       (cells; skipped in solid cells)
//   velocity: each MAC face, same with the flux-consistent lowpass (mean of the r x r fine faces on the coarse face plane)
// The increment is smooth (trilinear), so the fine detail of `hi` is kept; the next projection removes any divergence.
struct P { cx: u32, cy: u32, cz: u32, r: u32, axis: u32, alpha: f32, pad0: u32, pad1: u32 }
@group(0) @binding(0) var<storage, read> p: P;
@group(0) @binding(1) var<storage, read_write> hi_c: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> co_c: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> diff_c: array<f32>;
@group(0) @binding(4) var<storage, read_write> hi_v: array<f32>;
@group(0) @binding(5) var<storage, read> co_v: array<f32>;
@group(0) @binding(6) var<storage, read_write> diff_v: array<f32>;
@group(0) @binding(7) var<storage, read> lab: array<u32>;

fn cdim() -> vec3<u32> { return vec3<u32>(p.cx, p.cy, p.cz); }
fn fdim() -> vec3<u32> { return cdim() * p.r; }
fn face_dim_c() -> vec3<u32> {
    var d = cdim();
    if (p.axis == 0u) { d.x += 1u; } else if (p.axis == 1u) { d.y += 1u; } else { d.z += 1u; }
    return d;
}
fn face_dim_h() -> vec3<u32> {
    var d = fdim();
    if (p.axis == 0u) { d.x += 1u; } else if (p.axis == 1u) { d.y += 1u; } else { d.z += 1u; }
    return d;
}
fn comp(v: vec3<u32>, a: u32) -> u32 { if (a == 0u) { return v.x; } else if (a == 1u) { return v.y; } return v.z; }
fn setc(v: vec3<u32>, a: u32, x: u32) -> vec3<u32> {
    var o = v;
    if (a == 0u) { o.x = x; } else if (a == 1u) { o.y = x; } else { o.z = x; }
    return o;
}
fn lin(d: vec3<u32>, q: vec3<u32>) -> u32 { return q.x + d.x * (q.y + d.y * q.z); }
fn unlin(d: vec3<u32>, i: u32) -> vec3<u32> { return vec3<u32>(i % d.x, (i / d.x) % d.y, i / (d.x * d.y)); }

@compute @workgroup_size(64)
fn lp_dens(@builtin(global_invocation_id) g: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>) {
    let n = p.cx * p.cy * p.cz;
    let i = g.x + g.y * nw.x * 64u;
    if (i >= n) { return; }
    let q = unlin(cdim(), i);
    var s = 0.0;
    for (var a = 0u; a < p.r; a++) { for (var b = 0u; b < p.r; b++) { for (var c = 0u; c < p.r; c++) {
        s += hi_c[lin(fdim(), q * p.r + vec3<u32>(c, b, a))].x;
    } } }
    diff_c[i] = co_c[i].x - s / f32(p.r * p.r * p.r);
}

fn sample_c(pos: vec3<f32>) -> f32 {
    // pos in coarse-cell units relative to cell centres (cell i has its centre at i)
    let dm = vec3<i32>(cdim());
    let f = floor(pos);
    let t = pos - f;
    let i0 = vec3<i32>(f);
    var acc = 0.0;
    for (var k = 0; k < 2; k++) { for (var j = 0; j < 2; j++) { for (var l = 0; l < 2; l++) {
        let q = clamp(i0 + vec3<i32>(l, j, k), vec3<i32>(0), dm - vec3<i32>(1));
        let w = select(1.0 - t.x, t.x, l == 1) * select(1.0 - t.y, t.y, j == 1) * select(1.0 - t.z, t.z, k == 1);
        acc += w * diff_c[lin(cdim(), vec3<u32>(q))];
    } } }
    return acc;
}

@compute @workgroup_size(64)
fn nudge_dens(@builtin(global_invocation_id) g: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>) {
    let fd = fdim();
    let n = fd.x * fd.y * fd.z;
    let i = g.x + g.y * nw.x * 64u;
    if (i >= n) { return; }
    if (lab[i] == 2u) { return; }
    let q = unlin(fd, i);
    let pos = (vec3<f32>(q) + vec3<f32>(0.5)) / f32(p.r) - vec3<f32>(0.5);
    var c = hi_c[i];
    c.x = clamp(c.x + p.alpha * sample_c(pos), 0.0, 1.0);
    hi_c[i] = c;
}

@compute @workgroup_size(64)
fn lp_vel(@builtin(global_invocation_id) g: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>) {
    let fc = face_dim_c();
    let n = fc.x * fc.y * fc.z;
    let i = g.x + g.y * nw.x * 64u;
    if (i >= n) { return; }
    let q = unlin(fc, i);
    let fh = face_dim_h();
    // the two transverse axes
    let a = p.axis;
    let b1 = (a + 1u) % 3u;
    let b2 = (a + 2u) % 3u;
    var s = 0.0;
    for (var u = 0u; u < p.r; u++) { for (var v = 0u; v < p.r; v++) {
        var h = vec3<u32>(0u);
        h = setc(h, a, comp(q, a) * p.r);
        h = setc(h, b1, comp(q, b1) * p.r + u);
        h = setc(h, b2, comp(q, b2) * p.r + v);
        s += hi_v[lin(fh, h)];
    } }
    diff_v[i] = co_v[i] - s / f32(p.r * p.r);
}

@compute @workgroup_size(64)
fn nudge_vel(@builtin(global_invocation_id) g: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>) {
    let fh = face_dim_h();
    let n = fh.x * fh.y * fh.z;
    let i = g.x + g.y * nw.x * 64u;
    if (i >= n) { return; }
    let q = unlin(fh, i);
    let a = p.axis;
    let fd = fdim();
    // skip faces that touch a solid cell
    let ca = comp(q, a);
    if (ca > 0u) { if (lab[lin(fd, setc(q, a, ca - 1u))] == 2u) { return; } }
    if (ca < comp(fd, a)) { if (lab[lin(fd, q)] == 2u) { return; } }
    let fc = face_dim_c();
    let cdm = cdim();
    // position in the coarse face grid: along the axis, the face index; transversally, cell-centre coordinates
    var pos = vec3<f32>(0.0);
    for (var k = 0u; k < 3u; k++) {
        var c = 0.0;
        if (k == a) { c = f32(comp(q, k)) / f32(p.r); } else { c = (f32(comp(q, k)) + 0.5) / f32(p.r) - 0.5; }
        if (k == 0u) { pos.x = c; } else if (k == 1u) { pos.y = c; } else { pos.z = c; }
    }
    let f = floor(pos);
    let t = pos - f;
    let i0 = vec3<i32>(f);
    let dm = vec3<i32>(fc);
    var acc = 0.0;
    for (var k = 0; k < 2; k++) { for (var j = 0; j < 2; j++) { for (var l = 0; l < 2; l++) {
        let qq = clamp(i0 + vec3<i32>(l, j, k), vec3<i32>(0), dm - vec3<i32>(1));
        let w = select(1.0 - t.x, t.x, l == 1) * select(1.0 - t.y, t.y, j == 1) * select(1.0 - t.z, t.z, k == 1);
        acc += w * diff_v[lin(fc, vec3<u32>(qq))];
    } } }
    hi_v[i] += p.alpha * acc;
}
