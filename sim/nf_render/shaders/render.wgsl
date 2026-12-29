// The renderer: one compute kernel per pixel. Camera ray -> opaque scene (ground, analytic
// colliders) -> liquid iso-surface (reflection, one refraction bounce with absorption) ->
// ray march of the extinction grid in front of whatever was hit (`colour * T + S`).
// The network (`neural_fluids_scattering.wgsl`) is concatenated before this file.

const PI: f32 = 3.14159265;
const MAXLV: u32 = 5u;

struct Collider { a: vec4<f32>, b: vec4<f32>, c: vec4<f32> }

struct Params {
    eye: vec4<f32>,
    cam_x: vec4<f32>,
    cam_y: vec4<f32>,
    cam_z: vec4<f32>,
    size: vec4<u32>,         // width, height, collider count, debug view
    sun_dir: vec4<f32>,      // towards the sun
    sun_col: vec4<f32>,      // irradiance rgb, w: disc radiance multiplier
    sky_zenith: vec4<f32>,
    sky_horizon: vec4<f32>,
    sky_ground: vec4<f32>,
    ground: vec4<f32>,       // enabled, height, style, checker size
    ground_a: vec4<f32>,
    ground_b: vec4<f32>,     // w: haze density
    bg: vec4<f32>,           // override radiance, w: enabled
    vol_origin: vec4<f32>,   // xyz, dx
    vol_dims: vec4<u32>,     // nx, ny, nz, flags (bit0 enabled, bit1 per-cell colour)
    vol_a: vec4<f32>,        // g, ms strength, ambient strength, unused
    vol_albedo: vec4<f32>,
    vol_opts: vec4<u32>,     // max steps, ms interval, network on, self-shadow steps
    vol_b: vec4<f32>,        // step scale (cells per step)
    mip_off: array<vec4<u32>, 2>,
    liq_origin: vec4<f32>,   // xyz, cell size h
    liq_dims: vec4<u32>,     // gx, gy, gz, flags (bit0 enabled, bit1 sdf)
    liq_p: vec4<f32>,        // iso (field space), ior, unused, outside value
    liq_q: vec4<f32>,        // shadow strength
    liq_sigma: array<vec4<f32>, 4>,
    liq_scat: array<vec4<f32>, 4>,
    cols: array<Collider, 16>,
}

struct Frame { jitter: vec4<f32>, idx: vec4<u32> }

@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<uniform> F: Frame;
@group(0) @binding(2) var<storage, read> ext: array<f32>;
@group(0) @binding(3) var<storage, read> colbuf: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> peakbuf: array<u32>;
@group(0) @binding(5) var<storage, read> lfield: array<f32>;
@group(0) @binding(6) var<storage, read> lspec: array<vec4<f32>>;
@group(0) @binding(7) var<storage, read> lbricks: array<f32>;
@group(0) @binding(8) var<storage, read_write> outbuf: array<vec4<f32>>;

fn sun() -> vec3<f32> { return P.sun_dir.xyz; }
fn vol_on() -> bool { return (P.vol_dims.w & 1u) != 0u; }
fn liq_on() -> bool { return (P.liq_dims.w & 1u) != 0u; }

fn slab(ro: vec3<f32>, rd: vec3<f32>, bmin: vec3<f32>, bmax: vec3<f32>) -> vec2<f32> {
    let d = select(rd, vec3<f32>(1e-8), abs(rd) < vec3<f32>(1e-8));
    let inv = 1.0 / d;
    let t1 = (bmin - ro) * inv;
    let t2 = (bmax - ro) * inv;
    let lo = min(t1, t2);
    let hi = max(t1, t2);
    return vec2<f32>(max(max(lo.x, lo.y), lo.z), min(min(hi.x, hi.y), hi.z));
}

fn pixel_noise(px: vec2<u32>, s: u32) -> f32 {
    let ign = fract(52.9829189 * fract(dot(vec2<f32>(px), vec2<f32>(0.06711056, 0.00583715))));
    return fract(ign + 0.61803398875 * f32(s % 64u));
}

fn hash31(p: vec3<f32>) -> f32 {
    var q = fract(p * 0.1031);
    q += dot(q, q.zyx + 31.32);
    return fract((q.x + q.y) * q.z);
}
fn vnoise(p: vec2<f32>) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let u = f * f * (3.0 - 2.0 * f);
    let a = hash31(vec3<f32>(i, 1.0));
    let b = hash31(vec3<f32>(i + vec2<f32>(1.0, 0.0), 1.0));
    let c = hash31(vec3<f32>(i + vec2<f32>(0.0, 1.0), 1.0));
    let d = hash31(vec3<f32>(i + vec2<f32>(1.0, 1.0), 1.0));
    return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

// ── Sky, ambient ─────────────────────────────────────────────────────────────

fn sky_radiance(rd: vec3<f32>) -> vec3<f32> {
    if P.bg.w > 0.5 { return P.bg.xyz; }
    var c: vec3<f32>;
    if rd.y >= 0.0 {
        c = mix(P.sky_zenith.xyz, P.sky_horizon.xyz, pow(1.0 - clamp(rd.y, 0.0, 1.0), 3.0));
    } else {
        c = mix(P.sky_horizon.xyz, P.sky_ground.xyz, smoothstep(0.0, 0.2, -rd.y));
    }
    let cs = dot(rd, sun());
    let tint = P.sun_col.xyz / max(max(P.sun_col.x, max(P.sun_col.y, P.sun_col.z)), 1e-4);
    let disc = smoothstep(0.99996, 0.999985, cs) * P.sun_col.w;
    let glow = pow(max(cs, 0.0), 48.0) * 0.12 * min(max(P.sun_col.x, max(P.sun_col.y, P.sun_col.z)), 1.0);
    c += tint * (disc + glow);
    return c;
}

// Radiance of isotropic ambient light seen from a surface facing `n` (up: sky, down: bounce).
fn ambient(n: vec3<f32>) -> vec3<f32> {
    if P.bg.w > 0.5 { return P.bg.xyz; }
    let sky = 0.6 * P.sky_zenith.xyz + 0.4 * P.sky_horizon.xyz;
    let low = 0.7 * P.sky_ground.xyz + 0.1 * P.sun_col.xyz * sun().y;
    return mix(low, sky, clamp(0.5 + 0.5 * n.y, 0.0, 1.0));
}

// ── Colliders ────────────────────────────────────────────────────────────────

fn col_kind(i: u32) -> u32 { return u32(P.cols[i].a.w + 0.5); }

fn col_sdf(i: u32, p: vec3<f32>) -> f32 {
    let c = P.cols[i];
    let k = col_kind(i);
    if k == 0u { return length(p - c.a.xyz) - c.b.x; }
    if k == 1u {
        let q = abs(p - c.a.xyz) - c.b.xyz;
        return length(max(q, vec3<f32>(0.0))) + min(max(q.x, max(q.y, q.z)), 0.0);
    }
    let pa = p - c.a.xyz;
    let ba = c.b.xyz - c.a.xyz;
    let h = clamp(dot(pa, ba) / dot(ba, ba), 0.0, 1.0);
    return length(pa - ba * h) - c.b.w;
}

fn sphere_hit(ro: vec3<f32>, rd: vec3<f32>, c: vec3<f32>, r: f32) -> f32 {
    let oc = ro - c;
    let b = dot(oc, rd);
    let cc = dot(oc, oc) - r * r;
    let h = b * b - cc;
    if h < 0.0 { return -1.0; }
    return -b - sqrt(h);
}

fn col_hit(i: u32, ro: vec3<f32>, rd: vec3<f32>) -> f32 {
    let c = P.cols[i];
    let k = col_kind(i);
    if k == 0u { return sphere_hit(ro, rd, c.a.xyz, c.b.x); }
    if k == 1u {
        let s = slab(ro, rd, c.a.xyz - c.b.xyz, c.a.xyz + c.b.xyz);
        if s.x <= s.y && s.x > 0.0 { return s.x; }
        return -1.0;
    }
    let pa = c.a.xyz;
    let pb = c.b.xyz;
    let r = c.b.w;
    let ba = pb - pa;
    let oa = ro - pa;
    let baba = dot(ba, ba);
    let bard = dot(ba, rd);
    let baoa = dot(ba, oa);
    let rdoa = dot(rd, oa);
    let oaoa = dot(oa, oa);
    let a = baba - bard * bard;
    if a > 1e-7 * baba {
        let b = baba * rdoa - baoa * bard;
        let cc = baba * oaoa - baoa * baoa - r * r * baba;
        let h = b * b - a * cc;
        if h >= 0.0 {
            let t = (-b - sqrt(h)) / a;
            let y = baoa + t * bard;
            if y > 0.0 && y < baba && t > 0.0 { return t; }
        }
    }
    let t0 = sphere_hit(ro, rd, pa, r);
    let t1 = sphere_hit(ro, rd, pb, r);
    // an end cap only counts when the hit point is beyond the cylinder part
    var best = -1.0;
    if t0 > 0.0 {
        let y = dot(ba, ro + rd * t0 - pa);
        if y <= 0.0 { best = t0; }
    }
    if t1 > 0.0 {
        let y = dot(ba, ro + rd * t1 - pa);
        if y >= baba && (best < 0.0 || t1 < best) { best = t1; }
    }
    return best;
}

fn col_normal(i: u32, p: vec3<f32>) -> vec3<f32> {
    let e = vec2<f32>(1.0, -1.0) * 0.5773 * 1e-3;
    return normalize(e.xyy * col_sdf(i, p + e.xyy) + e.yyx * col_sdf(i, p + e.yyx)
        + e.yxy * col_sdf(i, p + e.yxy) + e.xxx * col_sdf(i, p + e.xxx));
}

fn col_soft(i: u32, p: vec3<f32>) -> f32 {
    var res = 1.0;
    var t = 0.01;
    let l = sun();
    for (var k = 0u; k < 16u; k++) {
        let h = col_sdf(i, p + l * t);
        res = min(res, 10.0 * h / t);
        if res < 0.002 { break; }
        t += clamp(h, 0.01, 0.6);
        if t > 40.0 { break; }
    }
    let r = clamp(res, 0.0, 1.0);
    return r * r * (3.0 - 2.0 * r);
}

// ── Volume access ────────────────────────────────────────────────────────────

fn vol_size() -> vec3<f32> { return vec3<f32>(P.vol_dims.xyz) * P.vol_origin.w; }
fn vol_peak() -> f32 { return bitcast<f32>(peakbuf[0]); }

fn level_dims(l: u32) -> vec3<u32> { return max(P.vol_dims.xyz >> vec3<u32>(l), vec3<u32>(1u)); }

fn ext_load(l: u32, c: vec3<i32>) -> f32 {
    let d = level_dims(l);
    let cc = vec3<u32>(clamp(c, vec3<i32>(0), vec3<i32>(d) - 1));
    return ext[P.mip_off[l / 4u][l % 4u] + cc.x + d.x * (cc.y + d.y * cc.z)];
}

// Trilinear extinction (1/m) at uvw in [0,1]^3 and mip `level`; zero outside the box.
fn ext_at(uvw: vec3<f32>, level: u32) -> f32 {
    if any(uvw < vec3<f32>(0.0)) || any(uvw > vec3<f32>(1.0)) { return 0.0; }
    let lv = min(level, MAXLV);
    let d = vec3<f32>(level_dims(lv));
    let q = uvw * d - 0.5;
    let b = floor(q);
    let f = q - b;
    let bi = vec3<i32>(b);
    let c000 = ext_load(lv, bi);
    let c100 = ext_load(lv, bi + vec3<i32>(1, 0, 0));
    let c010 = ext_load(lv, bi + vec3<i32>(0, 1, 0));
    let c110 = ext_load(lv, bi + vec3<i32>(1, 1, 0));
    let c001 = ext_load(lv, bi + vec3<i32>(0, 0, 1));
    let c101 = ext_load(lv, bi + vec3<i32>(1, 0, 1));
    let c011 = ext_load(lv, bi + vec3<i32>(0, 1, 1));
    let c111 = ext_load(lv, bi + vec3<i32>(1, 1, 1));
    return mix(mix(mix(c000, c100, f.x), mix(c010, c110, f.x), f.y),
               mix(mix(c001, c101, f.x), mix(c011, c111, f.x), f.y), f.z);
}

fn col_load(c: vec3<i32>) -> vec4<f32> {
    let d = P.vol_dims.xyz;
    let cc = vec3<u32>(clamp(c, vec3<i32>(0), vec3<i32>(d) - 1));
    return colbuf[cc.x + d.x * (cc.y + d.y * cc.z)];
}

// Extinction-weighted albedo at uvw (premultiplied colour over extinction).
fn albedo_at(uvw: vec3<f32>, e: f32) -> vec3<f32> {
    if (P.vol_dims.w & 2u) == 0u { return P.vol_albedo.xyz; }
    let d = vec3<f32>(P.vol_dims.xyz);
    let q = clamp(uvw, vec3<f32>(0.0), vec3<f32>(1.0)) * d - 0.5;
    let b = floor(q);
    let f = q - b;
    let bi = vec3<i32>(b);
    let c000 = col_load(bi).xyz;
    let c100 = col_load(bi + vec3<i32>(1, 0, 0)).xyz;
    let c010 = col_load(bi + vec3<i32>(0, 1, 0)).xyz;
    let c110 = col_load(bi + vec3<i32>(1, 1, 0)).xyz;
    let c001 = col_load(bi + vec3<i32>(0, 0, 1)).xyz;
    let c101 = col_load(bi + vec3<i32>(1, 0, 1)).xyz;
    let c011 = col_load(bi + vec3<i32>(0, 1, 1)).xyz;
    let c111 = col_load(bi + vec3<i32>(1, 1, 1)).xyz;
    let pm = mix(mix(mix(c000, c100, f.x), mix(c010, c110, f.x), f.y),
                 mix(mix(c001, c101, f.x), mix(c011, c111, f.x), f.y), f.z);
    return clamp(pm / max(e, 1e-9), vec3<f32>(0.0), vec3<f32>(1.0));
}

// Fraction of sun light reaching `p` through the volume (soft shadows on the ground and colliders).
fn vol_sun_trans(p: vec3<f32>) -> f32 {
    if !vol_on() { return 1.0; }
    let size = vol_size();
    let s = slab(p, sun(), P.vol_origin.xyz, P.vol_origin.xyz + size);
    let t0 = max(s.x, 0.0);
    if t0 >= s.y { return 1.0; }
    let n = 24u;
    let dt = (s.y - t0) / f32(n);
    var tau = 0.0;
    for (var i = 0u; i < n; i++) {
        let uvw = (p + sun() * (t0 + (f32(i) + 0.5) * dt) - P.vol_origin.xyz) / size;
        tau += ext_at(uvw, 1u);
    }
    return exp(-min(tau * dt, 60.0));
}

// ── Liquid field ─────────────────────────────────────────────────────────────

fn liq_dims() -> vec3<i32> { return vec3<i32>(P.liq_dims.xyz); }
fn liq_load(c: vec3<i32>) -> f32 {
    let d = liq_dims();
    let cc = vec3<u32>(clamp(c, vec3<i32>(0), d - 1));
    return lfield[cc.x + u32(d.x) * (cc.y + u32(d.y) * cc.z)];
}

fn liq_field(p: vec3<f32>) -> f32 {
    let q = (p - P.liq_origin.xyz) / P.liq_origin.w - 0.5;
    let d = vec3<f32>(liq_dims());
    if any(q < vec3<f32>(-1.0)) || any(q > d) { return P.liq_p.w; }
    let b = floor(q);
    let f = q - b;
    let bi = vec3<i32>(b);
    let c000 = liq_load(bi);
    let c100 = liq_load(bi + vec3<i32>(1, 0, 0));
    let c010 = liq_load(bi + vec3<i32>(0, 1, 0));
    let c110 = liq_load(bi + vec3<i32>(1, 1, 0));
    let c001 = liq_load(bi + vec3<i32>(0, 0, 1));
    let c101 = liq_load(bi + vec3<i32>(1, 0, 1));
    let c011 = liq_load(bi + vec3<i32>(0, 1, 1));
    let c111 = liq_load(bi + vec3<i32>(1, 1, 1));
    return mix(mix(mix(c000, c100, f.x), mix(c010, c110, f.x), f.y),
               mix(mix(c001, c101, f.x), mix(c011, c111, f.x), f.y), f.z);
}

// Aux channels of the liquid field buffer: 0 = kernel speed (m/s), 1 = density normalised to rest (aeration).
fn liq_aux(p: vec3<f32>, ch: u32) -> f32 {
    let d = liq_dims();
    let n = u32(d.x * d.y * d.z);
    let q = (p - P.liq_origin.xyz) / P.liq_origin.w - 0.5;
    let b = floor(q);
    let f = q - b;
    let bi = vec3<i32>(b);
    var v: array<f32, 8>;
    for (var k = 0u; k < 8u; k++) {
        let o = vec3<i32>(i32(k & 1u), i32((k >> 1u) & 1u), i32((k >> 2u) & 1u));
        let cc = vec3<u32>(clamp(bi + o, vec3<i32>(0), d - 1));
        v[k] = lfield[(1u + ch) * n + cc.x + u32(d.x) * (cc.y + u32(d.y) * cc.z)];
    }
    return mix(mix(mix(v[0], v[1], f.x), mix(v[2], v[3], f.x), f.y), mix(mix(v[4], v[5], f.x), mix(v[6], v[7], f.x), f.y), f.z);
}

fn liq_species(p: vec3<f32>) -> vec4<f32> {
    if (P.liq_dims.w & 2u) != 0u { return vec4<f32>(1.0, 0.0, 0.0, 0.0); }
    let q = (p - P.liq_origin.xyz) / P.liq_origin.w - 0.5;
    let d = liq_dims();
    let c = vec3<u32>(clamp(vec3<i32>(round(q)), vec3<i32>(0), d - 1));
    let s = lspec[c.x + u32(d.x) * (c.y + u32(d.y) * c.z)];
    let sum = s.x + s.y + s.z + s.w;
    if sum < 1e-6 { return vec4<f32>(1.0, 0.0, 0.0, 0.0); }
    return s / sum;
}

// Outward normal of the iso-surface (the field falls outwards).
fn liq_normal(p: vec3<f32>) -> vec3<f32> {
    let e = P.liq_origin.w * 0.75;
    let g = vec3<f32>(
        liq_field(p + vec3<f32>(e, 0.0, 0.0)) - liq_field(p - vec3<f32>(e, 0.0, 0.0)),
        liq_field(p + vec3<f32>(0.0, e, 0.0)) - liq_field(p - vec3<f32>(0.0, e, 0.0)),
        liq_field(p + vec3<f32>(0.0, 0.0, e)) - liq_field(p - vec3<f32>(0.0, 0.0, e)));
    let l = length(g);
    if l < 1e-12 { return vec3<f32>(0.0, 1.0, 0.0); }
    return -g / l;
}

// Normal from a wider stencil: the caustic estimate wants the slope of the swell, not of the particle-scale ripple.
fn liq_normal_wide(p: vec3<f32>, e: f32) -> vec3<f32> {
    let g = vec3<f32>(
        liq_field(p + vec3<f32>(e, 0.0, 0.0)) - liq_field(p - vec3<f32>(e, 0.0, 0.0)),
        liq_field(p + vec3<f32>(0.0, e, 0.0)) - liq_field(p - vec3<f32>(0.0, e, 0.0)),
        liq_field(p + vec3<f32>(0.0, 0.0, e)) - liq_field(p - vec3<f32>(0.0, 0.0, e)));
    let l = length(g);
    if l < 1e-12 { return vec3<f32>(0.0, 1.0, 0.0); }
    return -g / l;
}

fn liq_box_min() -> vec3<f32> { return P.liq_origin.xyz; }
fn liq_box_max() -> vec3<f32> { return P.liq_origin.xyz + vec3<f32>(liq_dims()) * P.liq_origin.w; }

struct LHit { hit: bool, t: f32, n: vec3<f32> }

// Outward normal at q where a ray leaves the liquid: the box face when q lies on one (a closed wall, the field is
// clamped there and has no gradient across it), else the field's own.
fn liq_exit_normal(q: vec3<f32>, dir: vec3<f32>) -> vec3<f32> {
    let h = P.liq_origin.w;
    let lo = q - liq_box_min();
    let hi = liq_box_max() - q;
    for (var a = 0u; a < 3u; a++) {
        if hi[a] < 0.02 * h && dir[a] > 0.0 { var n = vec3<f32>(0.0); n[a] = 1.0; return n; }
        if lo[a] < 0.02 * h && dir[a] < 0.0 { var n = vec3<f32>(0.0); n[a] = -1.0; return n; }
    }
    return liq_normal(q);
}

fn liquid_hit(ro: vec3<f32>, rd: vec3<f32>, tmax: f32) -> LHit {
    var r: LHit;
    r.hit = false;
    r.t = 0.0;
    r.n = vec3<f32>(0.0, 1.0, 0.0);
    let span = slab(ro, rd, liq_box_min(), liq_box_max());
    var t = max(span.x, 0.0);
    let tend = min(span.y, tmax);
    if t >= tend { return r; }
    let h = P.liq_origin.w;
    let iso = P.liq_p.x;
    let dt = h * 0.6;
    let bsz = 4.0 * h;
    let bd = (liq_dims() + 3) / 4;
    let dsafe = select(rd, vec3<f32>(1e-8), abs(rd) < vec3<f32>(1e-8));
    var prev = t;
    for (var i = 0u; i < 1024u; i++) {
        if t > tend { break; }
        let p = ro + rd * t;
        let bi = vec3<i32>(floor((p - P.liq_origin.xyz) / bsz));
        if all(bi >= vec3<i32>(0)) && all(bi < bd) {
            let bm = lbricks[u32(bi.x) + u32(bd.x) * (u32(bi.y) + u32(bd.y) * u32(bi.z))];
            if bm < iso {
                let bmin = P.liq_origin.xyz + vec3<f32>(bi) * bsz;
                let t2 = (bmin + bsz - ro) / dsafe;
                let t1 = (bmin - ro) / dsafe;
                let te = min(min(max(t1.x, t2.x), max(t1.y, t2.y)), max(t1.z, t2.z));
                t = max(te, t) + 1e-3 * h;
                prev = t;
                continue;
            }
        }
        let s = liq_field(p);
        if s >= iso && i == 0u && t <= span.x + 1e-6 {
            // the ray enters the box already inside the liquid (a closed wall): the face itself is the surface
            let t1 = (liq_box_min() - ro) / dsafe;
            let t2 = (liq_box_max() - ro) / dsafe;
            let te = min(t1, t2);
            var ax = 0u;
            if te.y > te.x { ax = 1u; }
            if te.z > max(te.x, te.y) { ax = 2u; }
            var nn = vec3<f32>(0.0);
            nn[ax] = -sign(rd[ax]);
            r.hit = true;
            r.t = t;
            r.n = nn;
            return r;
        }
        if s >= iso {
            var lo = prev;
            var hi = t;
            for (var k = 0u; k < 7u; k++) {
                let mid = 0.5 * (lo + hi);
                if liq_field(ro + rd * mid) >= iso { hi = mid; } else { lo = mid; }
            }
            r.hit = true;
            r.t = hi;
            r.n = liq_normal(ro + rd * hi);
            return r;
        }
        prev = t;
        t += dt;
    }
    return r;
}

// Approximate caustics (NOT photon-traced): for a ground point under the liquid, find where the sun ray leaves the
// surface, refract the sun through that surface point and through four nearby ones, and take the ratio of the ground
// area the four rays enclose with and without the surface slope (a flat surface gives 1). Focusing = area shrinks.
fn liq_caustic(g: vec3<f32>) -> f32 {
    let h = P.liq_origin.w;
    let iso = P.liq_p.x;
    let sd = sun();
    if liq_field(g + sd * (0.5 * h)) < iso { return 1.0; }
    var lo = 0.5 * h;
    var hi = lo;
    var found = false;
    for (var i = 0u; i < 96u; i++) {
        hi = lo + h * 0.7;
        if liq_field(g + sd * hi) < iso { found = true; break; }
        lo = hi;
    }
    if !found { return 1.0; }
    for (var k = 0u; k < 6u; k++) {
        let mid = 0.5 * (lo + hi);
        if liq_field(g + sd * mid) < iso { hi = mid; } else { lo = mid; }
    }
    let s = g + sd * hi;
    // the sun ray left through a closed side wall, not the free surface: no lens there
    let wlo = s - liq_box_min();
    let whi = liq_box_max() - s;
    if min(min(wlo.x, whi.x), min(wlo.z, whi.z)) < 3.0 * h { return 1.0; }
    let t1 = normalize(cross(sd, vec3<f32>(0.0, 0.0, 1.0)));
    let t2 = normalize(cross(sd, t1));
    let e = 5.0 * h;
    let ior = P.liq_p.y;
    let gy = P.ground.y;
    let ld = -sd;
    var q: array<vec3<f32>, 4>;
    var qr: array<vec3<f32>, 4>;
    for (var k = 0u; k < 4u; k++) {
        let sg = select(-1.0, 1.0, (k & 1u) == 1u);
        let off = select(t1 * sg, t2 * sg, k >= 2u) * e;
        let ps = s + off;
        let nn = liq_normal_wide(ps, 3.0 * h);
        let d1 = refract(ld, nn, 1.0 / ior);
        let d0 = refract(ld, vec3<f32>(0.0, 1.0, 0.0), 1.0 / ior);
        q[k] = ps + d1 * ((gy - ps.y) / min(d1.y, -0.05));
        qr[k] = ps + d0 * ((gy - ps.y) / min(d0.y, -0.05));
    }
    let a = abs(cross(q[1] - q[0], q[3] - q[2]).y);
    let ar = abs(cross(qr[1] - qr[0], qr[3] - qr[2]).y);
    let gain = ar / max(a, 0.04 * ar);
    // a thin film has no usable lens (its slope is the particle-scale ripple): fade out below ~10 cells of depth
    let fade = smoothstep(4.0 * h, 12.0 * h, hi * sd.y);
    return mix(1.0, clamp(gain, 0.5, 3.0), fade);
}

fn liq_sun_shadow(p: vec3<f32>) -> f32 {
    if !liq_on() { return 1.0; }
    let s = slab(p, sun(), liq_box_min(), liq_box_max());
    let t0 = max(s.x, 0.0);
    if t0 >= s.y { return 1.0; }
    // 20 coarse samples band visibly (10 cm steps over a 2 m box): finer, jittered per point so the rest is noise
    let n = 96u;
    let dt = (s.y - t0) / f32(n);
    let jit = hash31(p * 311.0 + vec3<f32>(F.jitter.x, F.jitter.y, 0.0) * 17.0);
    var inside = 0.0;
    for (var i = 0u; i < n; i++) {
        if liq_field(p + sun() * (t0 + (f32(i) + jit) * dt)) >= P.liq_p.x { inside += dt; }
    }
    var tr = exp(-inside * P.liq_q.x);
    if P.liq_q.z > 0.0 && P.ground.x > 0.5 && p.y < P.ground.y + 0.01 && inside > 0.0 {
        tr *= mix(1.0, liq_caustic(p), P.liq_q.z);
    }
    return tr;
}

// ── Lighting of the opaque scene ─────────────────────────────────────────────

fn sun_visibility(p: vec3<f32>, skip: i32) -> f32 {
    var v = 1.0;
    for (var i = 0u; i < min(P.size.z, 16u); i++) {
        if i32(i) == skip { continue; }
        v *= col_soft(i, p);
    }
    return v * vol_sun_trans(p) * liq_sun_shadow(p);
}

struct EnvHit { t: f32, kind: u32, idx: u32, n: vec3<f32> }

fn env_hit(ro: vec3<f32>, rd: vec3<f32>, tmax: f32, skip: i32) -> EnvHit {
    var h: EnvHit;
    h.t = tmax;
    h.kind = 0u;
    h.idx = 0u;
    h.n = vec3<f32>(0.0, 1.0, 0.0);
    if P.ground.x > 0.5 && rd.y < -1e-6 && ro.y > P.ground.y {
        let t = (P.ground.y - ro.y) / rd.y;
        if t > 1e-4 && t < h.t { h.t = t; h.kind = 1u; }
    }
    for (var i = 0u; i < min(P.size.z, 16u); i++) {
        if i32(i) == skip { continue; }
        let t = col_hit(i, ro, rd);
        if t > 1e-4 && t < h.t { h.t = t; h.kind = 2u; h.idx = i; }
    }
    if h.kind == 2u { h.n = col_normal(h.idx, ro + rd * h.t); }
    return h;
}

fn ground_albedo(p: vec3<f32>) -> vec3<f32> {
    let style = u32(P.ground.z + 0.5);
    let s = P.ground.w;
    if style == 0u {
        let c = floor(p.x / s) + floor(p.z / s);
        let k = c - 2.0 * floor(c * 0.5);
        let avg = 0.5 * (P.ground_a.xyz + P.ground_b.xyz);
        let fade = smoothstep(40.0 * s, 140.0 * s, length(p - P.eye.xyz));
        return mix(mix(P.ground_a.xyz, P.ground_b.xyz, k), avg, fade);
    }
    if style == 1u { return P.ground_a.xyz; }
    let q = p.xz / s;
    let n = 0.5 * vnoise(q) + 0.25 * vnoise(q * 2.1) + 0.15 * vnoise(q * 4.3) + 0.10 * vnoise(q * 9.1);
    return mix(P.ground_a.xyz, P.ground_b.xyz, smoothstep(0.2, 0.8, n));
}

fn light_surface(p: vec3<f32>, n: vec3<f32>, alb: vec3<f32>, skip: i32) -> vec3<f32> {
    let vis = sun_visibility(p + n * 2e-3, skip);
    let ndl = max(dot(n, sun()), 0.0);
    return alb * (P.sun_col.xyz * (vis * ndl / PI) + ambient(n));
}

fn shade_hit_basic(h: EnvHit, ro: vec3<f32>, rd: vec3<f32>) -> vec3<f32> {
    if h.kind == 0u { return sky_radiance(rd); }
    let p = ro + rd * h.t;
    if h.kind == 1u {
        var c = light_surface(p, vec3<f32>(0.0, 1.0, 0.0), ground_albedo(p), -1);
        if P.bg.w < 0.5 {
            c = mix(c, P.sky_horizon.xyz, 1.0 - exp(-h.t * P.ground_b.w));
        }
        return c;
    }
    let c = P.cols[h.idx];
    var col = light_surface(p, h.n, c.c.xyz, i32(h.idx));
    let vis = sun_visibility(p + h.n * 2e-3, i32(h.idx));
    let ndl = max(dot(h.n, sun()), 0.0);
    let hv = normalize(sun() - rd);
    col += P.sun_col.xyz * vis * ndl * pow(max(dot(h.n, hv), 0.0), 64.0) * (0.04 + 0.5 * c.c.w) * 2.9;
    return col;
}

fn env_radiance(ro: vec3<f32>, rd: vec3<f32>) -> vec3<f32> {
    return shade_hit_basic(env_hit(ro, rd, 1e30, -1), ro, rd);
}

fn shade_hit_full(h: EnvHit, ro: vec3<f32>, rd: vec3<f32>) -> vec3<f32> {
    var col = shade_hit_basic(h, ro, rd);
    if h.kind == 2u {
        let c = P.cols[h.idx];
        if c.c.w > 0.0 {
            let p = ro + rd * h.t;
            let cosi = clamp(dot(-rd, h.n), 0.0, 1.0);
            let f = c.c.w * (0.04 + 0.96 * pow(1.0 - cosi, 5.0));
            let r = reflect(rd, h.n);
            let rc = env_radiance(p + h.n * 2e-3, r);
            col = mix(col, rc, f);
        }
    }
    return col;
}

// ── Liquid shading ───────────────────────────────────────────────────────────

var<private> g_tau: vec3<f32>;
var<private> g_sc: vec3<f32>;
var<private> g_light: vec3<f32>;

// March inside the liquid from p0 along d: absorption and in-scatter accumulate in g_tau/g_sc.
// Returns (found exit 1/0, distance).
fn liquid_inside(p0: vec3<f32>, d: vec3<f32>, tmax: f32) -> vec2<f32> {
    let h = P.liq_origin.w;
    let iso = P.liq_p.x;
    let span = slab(p0, d, liq_box_min(), liq_box_max());
    let tbox = max(span.y, 0.0);
    let tlim = min(tmax, tbox);
    var t = 0.0;
    for (var i = 0u; i < 320u; i++) {
        let tn = min(t + h, tlim);
        let seg = tn - t;
        let w = liq_species(p0 + d * (0.5 * (t + tn)));
        var sig = vec3<f32>(0.0);
        var sct = vec3<f32>(0.0);
        for (var k = 0u; k < 4u; k++) {
            sig += w[k] * P.liq_sigma[k].xyz;
            sct += w[k] * P.liq_scat[k].xyz;
        }
        g_sc += exp(-g_tau) * sct * g_light * seg;
        g_tau += sig * seg;
        // near a floor the field falls off over the last half cell (particles keep off the wall): not an interface
        let at_floor = P.ground.x > 0.5 && (p0 + d * tn).y < P.ground.y + 0.8 * h && d.y < 0.0;
        if liq_field(p0 + d * tn) < iso && !at_floor {
            var lo = t;
            var hi = tn;
            for (var k = 0u; k < 6u; k++) {
                let mid = 0.5 * (lo + hi);
                if liq_field(p0 + d * mid) < iso { hi = mid; } else { lo = mid; }
            }
            return vec2<f32>(1.0, hi);
        }
        if tn >= tlim { return vec2<f32>(select(1.0, 0.0, tmax <= tbox), tn); }
        t = tn;
    }
    return vec2<f32>(0.0, t);
}

fn shade_liquid(ro: vec3<f32>, rd: vec3<f32>, lh: LHit) -> vec3<f32> {
    let h = P.liq_origin.w;
    let p = ro + rd * lh.t;
    var n = lh.n;
    if dot(n, rd) > 0.0 { n = -n; }
    let ior = P.liq_p.y;
    let cosi = clamp(dot(-rd, n), 0.0, 1.0);
    let f0 = pow((ior - 1.0) / (ior + 1.0), 2.0);
    let F = f0 + (1.0 - f0) * pow(1.0 - cosi, 5.0);
    let refl = env_radiance(p + n * 0.05 * h, reflect(rd, n));

    g_tau = vec3<f32>(0.0);
    g_sc = vec3<f32>(0.0);
    g_light = 0.5 * (P.sky_zenith.xyz + P.sky_horizon.xyz) * select(1.0, 0.0, P.bg.w > 0.5) + P.bg.xyz * P.bg.w
        + 0.25 * P.sun_col.xyz * max(sun().y, 0.2);
    var dir = refract(rd, n, 1.0 / ior);
    var pin = p - n * 0.05 * h;
    var refr = vec3<f32>(0.0);
    var done = false;
    for (var b = 0u; b < 3u; b++) {
        let e = env_hit(pin, dir, 1e4, -1);
        let r = liquid_inside(pin, dir, e.t);
        if r.x < 0.5 {
            refr = shade_hit_basic(e, pin, dir) * exp(-g_tau) + g_sc;
            done = true;
            break;
        }
        let q = pin + dir * r.y;
        let nq = liq_exit_normal(q, dir);
        let m = -nq;
        let od = refract(dir, m, ior);
        if dot(od, od) > 0.0 {
            refr = env_radiance(q + nq * 0.05 * h, od) * exp(-g_tau) + g_sc;
            done = true;
            break;
        }
        dir = reflect(dir, m);
        pin = q + m * 0.05 * h;
    }
    if !done { refr = sky_radiance(dir) * exp(-g_tau) + g_sc; }
    var col = F * refl + (1.0 - F) * refr;
    if P.liq_q.w > 0.0 {
        let hv = normalize(sun() - rd);
        let ndh = max(dot(n, hv), 0.0);
        col += P.sun_col.xyz * P.liq_q.w * F * pow(ndh, 500.0) * 6.0 * max(dot(n, sun()), 0.0);
    }
    if P.liq_q.y > 0.0 {
        let pin2 = p - n * 1.2 * h;
        let sp = liq_aux(pin2, 0u) / max(P.liq_p.z, 0.1);
        let wn = liq_aux(pin2, 1u);
        let vf = smoothstep(0.35, 1.1, sp);
        let aer = 1.0 - smoothstep(0.25, 0.9, wn);
        let nz = vnoise(p.xz * (0.25 / h) + p.y * 1.7) * 0.6 + vnoise(p.zy * (0.7 / h) + p.x * 2.1) * 0.4;
        let foam = clamp(P.liq_q.y * vf * (0.1 + 0.9 * aer) * (0.3 + 1.0 * nz), 0.0, 0.8);
        let fl = vec3<f32>(0.9, 0.93, 0.96) * (P.sun_col.xyz * (max(dot(n, sun()), 0.0) / PI) + ambient(n));
        col = mix(col, fl, foam);
    }
    return col;
}

// ── Volume march ─────────────────────────────────────────────────────────────

struct Probes { wi: vec3<f32>, a0: vec3<f32>, a1: vec3<f32>, side: f32 }

fn uvw_vec(d: vec3<f32>) -> vec3<f32> { return d / vol_size(); }

fn exit_units(uvw: vec3<f32>, d: vec3<f32>) -> f32 {
    var t = 1e9;
    for (var i = 0u; i < 3u; i++) {
        if d[i] > 1e-7 { t = min(t, (1.0 - uvw[i]) / d[i]); }
        else if d[i] < -1e-7 { t = min(t, -uvw[i] / d[i]); }
    }
    return max(select(t, 0.0, t > 1e8), 0.0);
}

fn probes_for(to_light: vec3<f32>) -> Probes {
    let sz = vol_size();
    let side = max(sz.x, max(sz.y, sz.z));
    let helper = select(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 1.0, 0.0), abs(to_light.y) < 0.9);
    let a0 = normalize(cross(to_light, helper));
    let a1 = normalize(cross(to_light, a0));
    var p: Probes;
    p.wi = uvw_vec(to_light * side);
    p.a0 = uvw_vec(a0 * side);
    p.a1 = uvw_vec(a1 * side);
    p.side = side;
    return p;
}

// Light the volume itself lets through from the sun to uvw: four coarse probes as the
// shipped feature does, or `steps` finer ones when requested.
fn self_trans(p: Probes, uvw: vec3<f32>, steps: u32, jit: f32) -> f32 {
    let reach = exit_units(uvw, p.wi);
    if reach <= 1e-5 { return 1.0; }
    if steps == 0u {
        let seg = reach * 0.25;
        let tau = ext_at(uvw + p.wi * (seg * 0.5), 1u) + ext_at(uvw + p.wi * (seg * 1.5), 2u)
            + ext_at(uvw + p.wi * (seg * 2.5), 2u) + ext_at(uvw + p.wi * (seg * 3.5), 3u);
        return exp(-min(tau * p.side * seg, 60.0));
    }
    let seg = reach / f32(steps);
    var tau = 0.0;
    for (var i = 0u; i < 64u; i++) {
        if i >= steps { break; }
        let lvl = min(i * 3u / steps, 2u);
        tau += ext_at(uvw + p.wi * (seg * (f32(i) + jit)), lvl);
    }
    return exp(-min(tau * p.side * seg, 60.0));
}

// The network's twelve inputs, as the shipped march builds them (see NOTES.md).
fn encode_inputs(p: Probes, uvw: vec3<f32>, e0: f32, peak: f32, alpha: f32, g_aniso: f32, cos_phase: f32) -> array<vec4<f32>, 3> {
    var f: array<vec4<f32>, 3>;
    let reach = exit_units(uvw, p.wi);
    let d = vec4<f32>(min(0.05, reach), min(0.2, reach), min(0.8, reach), min(2.4, reach));
    let sg = p.side;
    f[0].x = exp(-ext_at(uvw + p.wi * d.x, 0u) * sg * d.x);
    f[0].y = exp(-ext_at(uvw + p.wi * d.y, 1u) * sg * d.y);
    f[0].z = exp(-ext_at(uvw + p.wi * d.z, 2u) * sg * d.z);
    f[0].w = exp(-ext_at(uvw + p.wi * d.w, 3u) * sg * d.w);
    let lo = vec3<f32>(0.0);
    let hi = vec3<f32>(1.0);
    let ao0 = 0.5 * (ext_at(clamp(uvw + p.a0 * 0.12, lo, hi), 4u) + ext_at(clamp(uvw - p.a0 * 0.12, lo, hi), 4u));
    f[1].x = exp(-ao0 * sg * 0.12);
    let ao1 = 0.5 * (ext_at(clamp(uvw + p.a1 * 0.32, lo, hi), 5u) + ext_at(clamp(uvw - p.a1 * 0.32, lo, hi), 5u));
    f[1].y = exp(-ao1 * sg * 0.32);
    f[1].z = log(1.0 + e0 * sg);
    f[1].w = alpha;
    f[2].x = log(1.0 + peak * sg);
    f[2].y = clamp(g_aniso, -0.85, 0.85);
    f[2].z = clamp(cos_phase, -1.0, 1.0);
    let tau = e0 * sg * 0.05;
    f[2].w = tau / (1.0 + tau);
    return f;
}

fn hg_phase(cos_theta: f32, g: f32) -> f32 {
    let g2 = g * g;
    let denom = 1.0 + g2 - 2.0 * g * cos_theta;
    return (1.0 - g2) / (4.0 * PI * pow(max(denom, 1e-4), 1.5));
}

fn luminance(c: vec3<f32>) -> f32 { return dot(c, vec3<f32>(0.2126, 0.7152, 0.0722)); }

fn march_volume(ro: vec3<f32>, rd: vec3<f32>, t_end: f32, jitter: f32, behind: vec3<f32>) -> vec3<f32> {
    let size = vol_size();
    let dx = P.vol_origin.w;
    let span = slab(ro, rd, P.vol_origin.xyz, P.vol_origin.xyz + size);
    let t0 = max(span.x, 0.0);
    let t1 = min(span.y, t_end);
    if t0 >= t1 { return behind; }
    let max_steps = max(P.vol_opts.x, 8u);
    let nf = ceil((t1 - t0) / (dx * max(P.vol_b.x, 0.05)));
    let steps = clamp(u32(min(nf, 1e6)), 8u, max_steps);
    let dt = (t1 - t0) / f32(steps);
    let g_aniso = P.vol_a.x;
    let ms_strength = P.vol_a.y;
    let amb_strength = P.vol_a.z;
    let peak = vol_peak();
    let sun_on = max(P.sun_col.x, max(P.sun_col.y, P.sun_col.z)) > 0.0;
    let to_sun = sun();
    let probes = probes_for(to_sun);
    let phase = hg_phase(dot(rd, to_sun), g_aniso);
    let interval = max(P.vol_opts.y, 1u);
    let network = P.vol_opts.z != 0u;
    let ss_steps = P.vol_opts.w;
    var ms = vec2<f32>(0.0);
    var ms_valid = false;
    var vis = 1.0;
    var since = 0u;
    var T = 1.0;
    var S = vec3<f32>(0.0);
    let amb_up = ambient(vec3<f32>(0.0, 1.0, 0.0));
    let amb_dn = ambient(vec3<f32>(0.0, -1.0, 0.0));
    let up_uvw = uvw_vec(vec3<f32>(0.0, 1.0, 0.0));
    for (var i = 0u; i < 1024u; i++) {
        if i >= steps || T < 0.003 { break; }
        let t = t0 + (f32(i) + jitter) * dt;
        let pos = ro + rd * t;
        let uvw = (pos - P.vol_origin.xyz) / size;
        since++;
        if ext_at(uvw, 2u) <= 0.0 { continue; }
        let e = ext_at(uvw, 0u);
        if e <= 0.0 { continue; }
        let keep = exp(-min(e * dt, 60.0));
        let taken = T * (1.0 - keep);
        let albedo = albedo_at(uvw, e);
        let alpha = clamp(luminance(albedo), 0.0, 1.0);
        var light = vec3<f32>(0.0);
        if sun_on {
            if !ms_valid || since >= interval {
                vis = 1.0;
                for (var c = 0u; c < min(P.size.z, 16u); c++) { vis *= col_soft(c, pos); }
                if network && alpha > 1e-5 && taken > 1e-6 {
                    ms = neural_fluids_scattering(encode_inputs(probes, uvw, e, peak, alpha, g_aniso, dot(to_sun, rd))).xy;
                }
                ms_valid = true;
                since = 0u;
            }
            let self_t = self_trans(probes, uvw, ss_steps, jitter);
            light += albedo * P.sun_col.xyz * (phase * vis * self_t);
            if network && alpha > 1e-5 {
                light += (albedo * ms.x + albedo * albedo * ms.y) * P.sun_col.xyz * (ms_strength * vis);
            }
        }
        if amb_strength > 0.0 {
            // sky from above through the volume's own mass; bounce light from below
            let ao = exp(-(ext_at(clamp(uvw + up_uvw * 0.1, vec3<f32>(0.0), vec3<f32>(1.0)), 3u) * 0.1
                + ext_at(clamp(uvw + up_uvw * 0.3, vec3<f32>(0.0), vec3<f32>(1.0)), 4u) * 0.2) * probes.side * 0.9);
            light += albedo * mix(amb_dn, amb_up, ao) * amb_strength;
        }
        S += light * taken;
        T *= keep;
    }
    return behind * T + S;
}

// ── Entry points ─────────────────────────────────────────────────────────────

@compute @workgroup_size(8, 8)
fn cs_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = P.size.x;
    let hh = P.size.y;
    if gid.x >= w || gid.y >= hh { return; }
    let ndc = vec2<f32>((f32(gid.x) + 0.5 + F.jitter.x) / f32(w) * 2.0 - 1.0,
                        1.0 - (f32(gid.y) + 0.5 + F.jitter.y) / f32(hh) * 2.0);
    let ro = P.eye.xyz;
    let rd = normalize(P.cam_z.xyz + ndc.x * P.cam_x.xyz + ndc.y * P.cam_y.xyz);

    let eh = env_hit(ro, rd, 1e30, -1);
    var lh: LHit;
    lh.hit = false;
    lh.t = 0.0;
    lh.n = vec3<f32>(0.0, 1.0, 0.0);
    if liq_on() { lh = liquid_hit(ro, rd, eh.t); }
    let debug = P.size.w;
    var col: vec3<f32>;
    var t_end = eh.t;
    if debug == 1u {
        col = vec3<f32>(select(0.0, 1.0, lh.hit));
    } else if debug == 2u {
        col = select(vec3<f32>(0.0), lh.n * 0.5 + 0.5, lh.hit);
    } else if lh.hit {
        t_end = lh.t;
        col = shade_liquid(ro, rd, lh);
    } else {
        col = shade_hit_full(eh, ro, rd);
    }
    if lh.hit { t_end = lh.t; }
    if vol_on() && debug != 1u && debug != 2u {
        col = march_volume(ro, rd, min(t_end, 1e5), pixel_noise(gid.xy, F.idx.x), col);
    }
    if !(col.x == col.x) || !(col.y == col.y) || !(col.z == col.z) { col = vec3<f32>(0.0); }
    col = clamp(col, vec3<f32>(0.0), vec3<f32>(6e4));
    let i = gid.x + gid.y * w;
    if F.idx.x == 0u { outbuf[i] = vec4<f32>(col, 1.0); } else { outbuf[i] += vec4<f32>(col, 1.0); }
}

@compute @workgroup_size(8, 8)
fn cs_resolve(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = P.size.x;
    if gid.x >= w || gid.y >= P.size.y { return; }
    let i = gid.x + gid.y * w;
    outbuf[i] = outbuf[i] / f32(max(F.idx.y, 1u));
}
