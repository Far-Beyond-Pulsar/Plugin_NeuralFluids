use nf_core::Gpu;
use nf_render::procedural::*;
use nf_render::*;
use std::ops::Deref;
use std::sync::{Arc, Mutex, MutexGuard, OnceLock};

/// One device for the whole binary, used by one test at a time. A device per test deadlocks the process on
/// Windows: NVIDIA's driver loads a library while holding its own lock (`vkCreateDevice`), and a thread that
/// exits (wgpu's WGL instance thread, another test) holds the loader lock while its detach wants the driver's.
/// Concurrent instances also lose the Vulkan adapter now and then and fall back to DX12, whose FXC cannot
/// compile `cs_main`. One at a time also keeps the timings meaningful.
struct TestGpu {
    gpu: Arc<Gpu>,
    _turn: MutexGuard<'static, ()>,
}

impl Deref for TestGpu {
    type Target = Arc<Gpu>;
    fn deref(&self) -> &Arc<Gpu> {
        &self.gpu
    }
}

fn gpu() -> Option<TestGpu> {
    static G: OnceLock<Option<Arc<Gpu>>> = OnceLock::new();
    static TURN: Mutex<()> = Mutex::new(());
    let turn = TURN.lock().unwrap_or_else(|e| e.into_inner());
    let g = G.get_or_init(Gpu::new).clone();
    if g.is_none() {
        eprintln!("no GPU adapter, skipping");
    }
    g.map(|gpu| TestGpu { gpu, _turn: turn })
}

fn up(gpu: &Gpu, data: &[f32]) -> wgpu::Buffer {
    let b = gpu.storage("test", (data.len() * 4) as u64);
    gpu.upload(&b, data);
    b
}

fn up4(gpu: &Gpu, data: &[[f32; 4]]) -> wgpu::Buffer {
    let b = gpu.storage("test4", (data.len() * 16) as u64);
    gpu.upload(&b, data);
    b
}

fn camera(w: u32, h: u32, eye: [f32; 3], target: [f32; 3], fov: f32) -> Camera {
    Camera { eye, target, up: [0.0, 1.0, 0.0], fov_y: fov, width: w, height: h }
}

fn dark_sun(scene: &mut Scene) {
    scene.sun.intensity = 0.0;
    scene.sun.disc = 0.0;
}

#[test]
fn mlp_gpu_matches_cpu() {
    let Some(g) = gpu() else { return };
    let w = MlpWeights::shipped();
    let mut rng = Rng(7);
    let n = 4096;
    let mut feats = Vec::new();
    for _ in 0..n {
        // the feature ranges the march produces: transmittances, logs, albedo, g, cos
        let mut f = [0.0f32; 12];
        for k in 0..6 {
            f[k] = rng.f32();
        }
        f[6] = rng.range(0.0, 4.0);
        f[7] = rng.f32();
        f[8] = rng.range(0.0, 4.0);
        f[9] = rng.range(-0.85, 0.85);
        f[10] = rng.range(-1.0, 1.0);
        f[11] = rng.f32();
        feats.extend_from_slice(&f);
    }
    let gpu_out = mlp_eval_gpu(&g, &w, &feats);
    let mut max_diff = 0.0f32;
    let mut max_val = 0.0f32;
    for i in 0..n {
        let mut f = [0.0f32; 12];
        f.copy_from_slice(&feats[i * 12..i * 12 + 12]);
        let c = w.eval_cpu(&f);
        for k in 0..2 {
            max_diff = max_diff.max((c[k] - gpu_out[i][k]).abs());
            max_val = max_val.max(c[k]);
        }
    }
    println!("mlp parity: max abs diff {max_diff:e} over {n} samples, max output {max_val}");
    assert!(max_diff < 1e-4, "max diff {max_diff}");
    assert!(max_val > 0.0);
}

#[test]
fn sphere_transmittance_matches_beer_lambert() {
    let Some(g) = gpu() else { return };
    let dims = [128u32, 128, 128];
    let dx = 0.01f32;
    let origin = [0.0f32; 3];
    let centre = [0.64f32; 3];
    let (radius, sigma) = (0.5f32, 1.0f32);
    let ext = up(&g, &ball_coverage(dims, dx, origin, centre, radius, sigma));
    let (w, h) = (64u32, 64u32);
    let eye = [0.64, 0.64, -3.0];
    let fov = 0.25f32;
    let mut scene = Scene::new(camera(w, h, eye, centre, fov));
    scene.ground = None;
    scene.background = Some([1.0, 1.0, 1.0]);
    dark_sun(&mut scene);
    let vol = VolumeSource {
        dims,
        origin,
        dx,
        extinction: Some(&ext),
        colour: VolumeColour::Uniform([0.0; 3]),
        extinction_scale: 1.0,
    };
    let mut opts = RenderOptions::default();
    opts.volume.ambient = 0.0;
    opts.volume.step_cells = 0.5;
    opts.volume.max_steps = 400;
    let mut r = Renderer::new(&g);
    let img = r.render(&scene, Some(&vol), None, &opts);
    let th = (fov * 0.5).tan();
    let mut worst = 0.0f32;
    let mut checked = 0;
    for py in (0..h).step_by(3) {
        for px in (0..w).step_by(3) {
            let ndc = [(px as f32 + 0.5) / w as f32 * 2.0 - 1.0, 1.0 - (py as f32 + 0.5) / h as f32 * 2.0];
            let d = [ndc[0] * th, ndc[1] * th, 1.0f32];
            let l = (d[0] * d[0] + d[1] * d[1] + 1.0).sqrt();
            let d = [d[0] / l, d[1] / l, d[2] / l];
            let oc = [eye[0] - centre[0], eye[1] - centre[1], eye[2] - centre[2]];
            let b = oc[0] * d[0] + oc[1] * d[1] + oc[2] * d[2];
            let c = oc[0] * oc[0] + oc[1] * oc[1] + oc[2] * oc[2] - radius * radius;
            let disc = b * b - c;
            let chord = if disc > 0.0 { 2.0 * disc.sqrt() } else { 0.0 };
            let expect = (-sigma * chord).exp();
            let got = img[((py * w + px) * 4) as usize];
            if chord > 0.3 {
                let rel = (got - expect).abs() / expect;
                if rel > worst { worst = rel; println!("worst so far: chord {chord} got {got} expect {expect}"); }
                checked += 1;
            } else if chord == 0.0 && (oc[0] * oc[0] + oc[1] * oc[1] + oc[2] * oc[2] - b * b).sqrt() > radius + 0.03 {
                assert!((got - 1.0).abs() < 1e-5, "outside the ball the background must be untouched, got {got}");
            }
        }
    }
    println!("sphere transmittance: worst relative error {:.4}% over {checked} pixels", worst * 100.0);
    assert!(checked > 100);
    assert!(worst < 0.01, "worst relative error {worst}");
}

#[test]
fn box_transmittance_exact() {
    let Some(g) = gpu() else { return };
    let dims = [64u32, 64, 64];
    let dx = 0.02f32;
    let ext = up(&g, &vec![0.8f32; 64 * 64 * 64]);
    let mut scene = Scene::new(camera(16, 16, [0.64, 0.64, -4.0], [0.64, 0.64, 0.64], 0.02));
    scene.ground = None;
    scene.background = Some([1.0; 3]);
    dark_sun(&mut scene);
    let vol = VolumeSource { dims, origin: [0.0; 3], dx, extinction: Some(&ext), colour: VolumeColour::Uniform([0.0; 3]), extinction_scale: 1.0 };
    let mut opts = RenderOptions::default();
    opts.volume.ambient = 0.0;
    let mut r = Renderer::new(&g);
    let img = r.render(&scene, Some(&vol), None, &opts);
    let expect = (-0.8f32 * 1.28).exp();
    let got = img[((8 * 16 + 8) * 4) as usize];
    println!("box: got {got} expect {expect}");
    assert!((got - expect).abs() / expect < 0.005);
}

#[test]
fn liquid_ball_silhouette_radius() {
    let Some(g) = gpu() else { return };
    let spacing = 0.01f32;
    let rb = 0.4f32;
    let parts = lattice_particles([-0.45; 3], [0.45; 3], spacing, |p| if (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt() <= rb { Some(0.0) } else { None });
    println!("ball particles: {}", parts.len());
    let buf = up4(&g, &parts);
    let (w, h) = (512u32, 512u32);
    let d = 3.0f32;
    let focal = 1115.0f32;
    let fov = 2.0 * (h as f32 * 0.5 / focal).atan();
    let mut scene = Scene::new(camera(w, h, [0.0, 0.0, -d], [0.0; 3], fov));
    scene.ground = None;
    scene.background = Some([1.0; 3]);
    let liq = LiquidSource {
        field: LiquidField::Particles { buffer: &buf, count: parts.len() as u32, spacing },
        box_min: [-0.52; 3],
        box_max: [0.52; 3],
        species: [LiquidSpecies::water(); 4],
        iso: 0.5,
        ior: 1.33,
        cell: None,
        kernel: None,
    };
    let mut opts = RenderOptions::default();
    opts.debug = DebugView::LiquidMask;
    let mut r = Renderer::new(&g);
    let img = r.render(&scene, None, Some(&liq), &opts);
    let area: f32 = img.chunks(4).map(|p| p[0]).sum();
    let r_px = (area / std::f32::consts::PI).sqrt();
    let expect = focal * (rb / d).asin().tan();
    let err_px = (r_px - expect).abs();
    println!("silhouette radius {r_px:.2} px, analytic {expect:.2} px, error {err_px:.2} px = {:.2}%", err_px / expect * 100.0);
    assert!(err_px < 1.5, "error {err_px} px");
    assert!(err_px / expect < 0.015);
    // surface is not a lump: the central pixel is a hit and a corner is not
    assert!(img[((h / 2 * w + w / 2) * 4) as usize] > 0.5 && img[0] < 0.5);
}

#[test]
fn liquid_sdf_path_silhouette() {
    let Some(g) = gpu() else { return };
    let n = 96u32;
    let dx = 0.01f32;
    let origin = [-0.48f32; 3];
    let rb = 0.3f32;
    let mut sdf = vec![0.0f32; (n * n * n) as usize];
    for z in 0..n {
        for y in 0..n {
            for x in 0..n {
                let p = [origin[0] + (x as f32 + 0.5) * dx, origin[1] + (y as f32 + 0.5) * dx, origin[2] + (z as f32 + 0.5) * dx];
                sdf[(x + n * (y + n * z)) as usize] = (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt() - rb;
            }
        }
    }
    let buf = up(&g, &sdf);
    let (w, h) = (256u32, 256u32);
    let d = 3.0f32;
    let focal = 600.0f32;
    let fov = 2.0 * (h as f32 * 0.5 / focal).atan();
    let mut scene = Scene::new(camera(w, h, [0.0, 0.0, -d], [0.0; 3], fov));
    scene.ground = None;
    scene.background = Some([1.0; 3]);
    let liq = LiquidSource {
        field: LiquidField::Sdf { buffer: &buf, dims: [n, n, n], origin, dx },
        box_min: [0.0; 3],
        box_max: [0.0; 3],
        species: [LiquidSpecies::water(); 4],
        iso: 0.0,
        ior: 1.33,
        cell: None,
        kernel: None,
    };
    let mut opts = RenderOptions::default();
    opts.debug = DebugView::LiquidMask;
    let mut r = Renderer::new(&g);
    let img = r.render(&scene, None, Some(&liq), &opts);
    let area: f32 = img.chunks(4).map(|p| p[0]).sum();
    let r_px = (area / std::f32::consts::PI).sqrt();
    let expect = focal * (rb / d).asin().tan();
    println!("sdf silhouette radius {r_px:.2} px, analytic {expect:.2} px");
    assert!((r_px - expect).abs() < 1.5);
}

fn random_scene(g: &Gpu, seed: u64) -> (Scene, Vec<f32>, Vec<[f32; 4]>) {
    let mut rng = Rng(seed);
    let mut scene = Scene::new(camera(64, 48, [rng.range(-1.0, 1.0), rng.range(0.3, 1.5), rng.range(-3.0, -1.5)], [0.0, 0.4, 0.0], rng.range(0.5, 1.2)));
    scene.sun.dir = [rng.range(-1.0, 1.0), rng.range(0.1, 1.0), rng.range(-1.0, 1.0)];
    scene.sun.intensity = rng.range(0.0, 8.0);
    for _ in 0..rng.next_u32() % 4 {
        let c = [rng.range(-0.6, 0.6), rng.range(0.1, 0.8), rng.range(-0.6, 0.6)];
        let shape = match rng.next_u32() % 3 {
            0 => Shape::Sphere { centre: c, radius: rng.range(0.05, 0.3) },
            1 => Shape::Box { centre: c, half: [rng.range(0.05, 0.3), rng.range(0.05, 0.3), rng.range(0.05, 0.3)] },
            _ => Shape::Capsule { a: c, b: [c[0] + 0.3, c[1] + 0.2, c[2]], radius: rng.range(0.03, 0.15) },
        };
        scene.colliders.push(Collider { shape, colour: [rng.f32(), rng.f32(), rng.f32()], reflectivity: rng.f32() });
    }
    let _ = g;
    let vol = plume([32, 48, 32], rng.range(0.5, 40.0), seed as u32);
    let parts = splash(0.04, seed);
    (scene, vol, parts)
}

#[test]
fn random_scenes_are_finite() {
    let Some(g) = gpu() else { return };
    let mut r = Renderer::new(&g);
    for seed in 1..=6u64 {
        let (scene, vol, parts) = random_scene(&g, seed);
        let ext = up(&g, &vol);
        let pb = up4(&g, &parts);
        let v = VolumeSource {
            dims: [32, 48, 32],
            origin: [-0.5, 0.0, -0.5],
            dx: 1.0 / 32.0,
            extinction: Some(&ext),
            colour: VolumeColour::Uniform([0.9, 0.8, 0.7]),
            extinction_scale: 1.0,
        };
        let liq = LiquidSource {
            field: LiquidField::Particles { buffer: &pb, count: parts.len() as u32, spacing: 0.04 },
            box_min: [-1.0, 0.0, -1.0],
            box_max: [1.0, 1.2, 1.0],
            species: [LiquidSpecies::water(); 4],
            iso: 0.3,
            ior: 1.33,
            cell: None,
            kernel: None,
        };
        let mut opts = RenderOptions::default();
        opts.samples = 2;
        for (vv, ll) in [(Some(&v), None), (None, Some(&liq)), (Some(&v), Some(&liq))] {
            let img = r.render(&scene, vv, ll, &opts);
            assert_eq!(img.len(), 64 * 48 * 4);
            for (i, x) in img.iter().enumerate() {
                assert!(x.is_finite() && *x >= 0.0, "seed {seed} pixel float {i} = {x}");
            }
        }
    }
    println!("random scenes: 18 renders, all finite and non-negative");
}

fn plume_scene(g: &Gpu, intensity: f32) -> (Scene, wgpu::Buffer) {
    let ext = up(g, &plume([48, 64, 48], 30.0, 3));
    let mut scene = Scene::new(camera(96, 96, [0.0, 0.7, -2.2], [0.0, 0.6, 0.0], 0.7));
    scene.ground = None;
    scene.background = Some([0.7, 0.7, 0.7]);
    scene.sun.intensity = intensity;
    (scene, ext)
}

#[test]
fn unlit_absorbing_medium_never_brightens() {
    let Some(g) = gpu() else { return };
    let (scene, ext) = plume_scene(&g, 0.0);
    let v = VolumeSource { dims: [48, 64, 48], origin: [-0.5, 0.0, -0.5], dx: 1.0 / 48.0, extinction: Some(&ext), colour: VolumeColour::Uniform([0.95; 3]), extinction_scale: 1.0 };
    let mut opts = RenderOptions::default();
    opts.volume.ambient = 0.0;
    let mut r = Renderer::new(&g);
    let img = r.render(&scene, Some(&v), None, &opts);
    let mut max = 0.0f32;
    let mut min = 1.0f32;
    for p in img.chunks(4) {
        for c in 0..3 {
            max = max.max(p[c]);
            min = min.min(p[c]);
        }
    }
    println!("unlit medium: pixel range [{min}, {max}] over background 0.7");
    assert!(max <= 0.7 + 1e-5);
    assert!(min < 0.5, "the medium must actually absorb something, min {min}");
}

#[test]
fn network_adds_energy_and_can_be_switched_off() {
    let Some(g) = gpu() else { return };
    let (mut scene, ext) = plume_scene(&g, 6.0);
    scene.background = Some([0.0; 3]);
    let v = VolumeSource { dims: [48, 64, 48], origin: [-0.5, 0.0, -0.5], dx: 1.0 / 48.0, extinction: Some(&ext), colour: VolumeColour::Uniform([0.95; 3]), extinction_scale: 1.0 };
    let mut r = Renderer::new(&g);
    let mut opts = RenderOptions::default();
    opts.volume.ambient = 0.0;
    opts.samples = 4;
    let on = r.render(&scene, Some(&v), None, &opts);
    opts.volume.network = false;
    let off = r.render(&scene, Some(&v), None, &opts);
    let (mut sum_on, mut sum_off, mut worst_neg) = (0.0f64, 0.0f64, 0.0f32);
    for (a, b) in on.chunks(4).zip(off.chunks(4)) {
        for c in 0..3 {
            sum_on += a[c] as f64;
            sum_off += b[c] as f64;
            worst_neg = worst_neg.min(a[c] - b[c]);
        }
    }
    println!("network on: {sum_on:.2}, off: {sum_off:.2}, ratio {:.3}, worst negative diff {worst_neg:e}", sum_on / sum_off);
    assert!(sum_off > 1.0, "the lit plume should be visible");
    assert!(sum_on > sum_off * 1.02, "the network should add visible multiple scattering");
    assert!(worst_neg > -1e-4, "the network term is non-negative");
}

#[test]
fn render_time_960x540_128_cubed() {
    let Some(g) = gpu() else { return };
    let dims = [128u32, 128, 128];
    let ext = up(&g, &plume(dims, 25.0, 5));
    let mut scene = Scene::new(camera(960, 540, [0.0, 0.9, -2.4], [0.0, 0.7, 0.0], 0.8));
    scene.colliders.push(Collider { shape: Shape::Sphere { centre: [0.7, 0.3, 0.0], radius: 0.3 }, colour: [0.8, 0.3, 0.2], reflectivity: 0.2 });
    let v = VolumeSource { dims, origin: [-0.64, 0.0, -0.64], dx: 0.01, extinction: Some(&ext), colour: VolumeColour::Uniform([0.92; 3]), extinction_scale: 1.0 };
    let mut r = Renderer::new(&g);
    let mut opts = RenderOptions::default();
    opts.measure = true;
    let mut times = Vec::new();
    for i in 0..8 {
        let _ = r.render_to_buffer(&scene, Some(&v), None, &opts);
        if i >= 3 {
            times.push(r.last_ms);
        }
    }
    times.sort_by(|a, b| a.partial_cmp(b).unwrap());
    println!("960x540 128^3 volume, 1 spp, network on: median {:.2} ms (min {:.2}, max {:.2}) [shared GPU]", times[2], times[0], times[4]);
    assert!(times[2] < 100.0);
}

#[test]
fn render_time_dense_ball_960x540() {
    let Some(g) = gpu() else { return };
    let dims = [128u32; 3];
    let ext = up(&g, &smoke_ball(dims, 70.0, 4));
    // close camera: the ball fills most of the frame
    let scene = Scene::new(camera(960, 540, [0.0, 0.64, -1.5], [0.0, 0.64, 0.0], 0.9));
    let v = VolumeSource { dims, origin: [-0.64, 0.0, -0.64], dx: 0.01, extinction: Some(&ext), colour: VolumeColour::Uniform([0.92; 3]), extinction_scale: 1.0 };
    let mut r = Renderer::new(&g);
    let mut opts = RenderOptions::default();
    opts.measure = true;
    let mut t_on = Vec::new();
    for i in 0..8 {
        let _ = r.render_to_buffer(&scene, Some(&v), None, &opts);
        if i >= 3 {
            t_on.push(r.last_ms);
        }
    }
    opts.volume.network = false;
    let mut t_off = Vec::new();
    for i in 0..8 {
        let _ = r.render_to_buffer(&scene, Some(&v), None, &opts);
        if i >= 3 {
            t_off.push(r.last_ms);
        }
    }
    t_on.sort_by(|a, b| a.partial_cmp(b).unwrap());
    t_off.sort_by(|a, b| a.partial_cmp(b).unwrap());
    println!("dense ball fills frame, 960x540, 128^3, 1 spp: network on median {:.2} ms, off {:.2} ms [shared GPU]", t_on[2], t_off[2]);
    assert!(t_on[2] < 50.0);
}
