# nf_render

Headless GPU renderer (wgpu 30 compute, no window): volume ray march with the shipped
multiple-scattering network, liquid iso-surface, analytic colliders, ground, sky. Output is
linear HDR RGBA f32; CPU tone map (ACES-like, Narkowicz fit) + sRGB for PNG/GIF.

## API (`src/lib.rs`)

* `Renderer::new(&Arc<Gpu>)` / `with_weights`; `render(&Scene, Option<&VolumeSource>, Option<&LiquidSource>, &RenderOptions) -> Vec<f32>`
  (`w*h*4`, row 0 on top) and `render_to_buffer(...) -> &wgpu::Buffer` (resolved GPU buffer, valid until the next render).
  `RenderOptions { samples, volume: VolumeSettings, liquid_shadow, debug, measure }`; `measure` waits for the GPU and sets `Renderer::last_ms`.
* `Scene { camera, sun, sky, ground: Option<Ground>, colliders (<= 16), background: Option<rgb> }`.
  `Camera { eye, target, up, fov_y (radians, full vertical), width, height }`.
  `Sun { dir (towards the sun), colour, intensity (irradiance), disc }`. Ground: checker / flat / noise, height, haze.
  Colliders: sphere, AABB, capsule, colour, reflectivity. `background` replaces sky and ground by a constant radiance (tests).
* `VolumeSource { dims, origin, dx, extinction: Option<&Buffer>, colour, extinction_scale }`, grid convention of `DESIGN.md`.
  Colour: `Uniform(albedo)`, `PerCell(vec4 buffer)`, `Species { fractions: vec4 buffer (up to 4), species: [SpeciesVolume; 4] }`
  (extinction = sum f_k ext_k, albedo extinction-weighted; the extinction buffer is then unused).
  `VolumeSettings`: anisotropy, `network` on/off (the comparison switch), ms strength, `ms_interval`, `max_steps`, `step_cells`,
  `self_shadow_steps` (0 = the feature's 4 coarse probes), `ambient`.
* `LiquidSource { field, box_min/max, species: [LiquidSpecies; 4] (absorption, in-scatter per metre), iso, ior, cell, kernel }`.
  `LiquidField::Particles { buffer (vec4 xyz + species-as-float), count, spacing }` is splatted (fixed-point atomics, poly6, radius
  `kernel * spacing`, default 1.6, cell `spacing/2`) and normalised so a packed lattice is 1.0 (iso 0.5 = geometric boundary);
  `LiquidField::Sdf { buffer, dims, origin, dx }` is the alternate path (negative inside, iso = level).
* Output: `tonemap_rgba8`, `save_png`, `to_image`, `GifWriter::new(path, delay_ms, downscale, quality, exposure)` + `add_frame_hdr` (looping, per-frame NeuQuant palette, box downscale).
  Supersampling: `samples` jittered (R2 sequence) passes accumulated in the output buffer and divided in a resolve pass.
* `procedural`: plume, smoke ball, ball coverage, lattice/jittered particles, splash pattern (test scene generators).
* `mlp_eval_gpu` + `MlpWeights::eval_cpu`: the parity pair.

## Shaders (`shaders/`)

| file | what |
|---|---|
| `mlp.wgsl` | verbatim copy of the plugin's `neural_fluids_mlp.wgsl` |
| `prep.wgsl` | `cs_prep` (inputs -> level-0 extinction + premultiplied colour + peak via atomicMax), `cs_mip` (box-filtered pyramid, 6 levels) |
| `liquid.wgsl` | `cs_splat`, `cs_convert`, `cs_sdf`, `cs_bricks` (4^3 brick maxima for empty-space skipping) |
| `render.wgsl` | `cs_main` (one thread per pixel: collider/ground hit, liquid iso-surface with Fresnel + one refraction bounce + Beer-Lambert + TIR up to 3 bounces, volume march `colour*T + S`), `cs_resolve` |
| `mlp_test.wgsl` | parity harness |

## What replicates the shipped feature (`neural_fluids_march.wgsl`)

Same 12 network inputs (four light-ward transmittances at 0.05/0.2/0.8/2.4 of the volume's largest side on mips 0-3, two
ambient-occlusion shells on mips 4-5, log local density, albedo luminance, log peak sigma_t, anisotropy, phase cosine, near-field step),
same space (units of the largest side), same mip-pyramid reads, same combination `(albedo*ms.x + albedo^2*ms.y) * E * ms_strength * visibility`
added to single scattering, evaluated every `ms_interval` steps, same HG phase and `taken = T*(1-exp(-sigma dt))` accumulation.
Differences, deliberate or forced:
* The plugin's density is an R8 shape in [0,1] times a scalar `density`. Here the field is real extinction (1/m); `sigma_t*rho` becomes `ext*side` and
  `v.density` (the peak) is the grid maximum found by the prep pass. Equivalent for the features, but a grid with one hot cell changes f[8] for the whole volume.
* Mips are my own box filter on f32 (the plugin uses hardware mips of an R8 texture); non-power-of-two dims use clamped floor halving.
* Sun shadowing by colliders is an analytic soft shadow (sphere-traced SDF) instead of shadow maps. Self shadowing defaults to 12 finer probes
  (`self_shadow_steps = 0` gives the feature's 4 coarse ones). The sky ambient single-scatter term (`ambient`) does not exist in the plugin (set 0 to match it).
* One volume per render (the plugin marches up to 4); no point/spot lights, no edge fade, no temporal reprojection / half-resolution upsample.

## Tests (`tests/render_tests.rs`, `cargo test -p nf_render --release`)

All 10 pass (4090, shared with other agents' work):
* `mlp_gpu_matches_cpu`: 4096 random in-range feature vectors, max abs diff 2.1e-7 (limit 1e-4).
* `sphere_transmittance_matches_beer_lambert`: voxelised sphere (R 0.5 m, sigma 1/m, 128^3), 392 pixels with chord > 0.3 m, worst relative error of T 0.42% (limit 1%).
  Rays near the limb (chord 0.2-0.3 m, 20-30 cells) reach 1.04% because the voxelised sphere radius is only exact to a fraction of a cell there; they are excluded from the assertion.
  Pixels that miss the sphere by more than 3 cells are exactly the background.
* `box_transmittance_exact`: constant extinction filling the grid, T = 0.35915 vs 0.35916.
* `liquid_ball_silhouette_radius`: 267,761 lattice particles forming a ball of radius 0.4 m, 150.75 px vs 150.01 px analytic (0.75 px, 0.50%).
* `liquid_sdf_path_silhouette`: analytic SDF sphere, 60.31 px vs 60.30 px.
* `random_scenes_are_finite`: 6 seeds x (volume, liquid, both) with random colliders/sun/camera: every float finite and >= 0.
* `unlit_absorbing_medium_never_brightens`: sun 0, ambient 0, albedo 0.95 over background 0.7: max pixel 0.7, min 0.0012 (it does absorb).
* `network_adds_energy_and_can_be_switched_off`: network on/off total 854 vs 390 (x2.19 on this dense lit plume on black), never below the off image (worst diff 0).
* Timing tests (below).

## Measured times (RTX 4090, 960x540, 128^3 volume, 1 spp, network on, ms_interval 2, 12 self-shadow probes, ground + collider; GPU shared with other agents, so indicative)

* Sparse plume (small on screen): median 1.2 ms.
* Dense smoke ball filling the frame: network on 3.7 ms, off 2.0 ms.
* 4 spp 960x540 beauty renders in the example: smoke ball 9 ms, 90k-particle pool 3-5 ms (includes splat), including readback-free measure.
Both well under the 50 ms target. A final benchmark with nothing else on the GPU has not been run.

## Visuals

`cargo run -p nf_render --release --example scenes [smoke_ball|plume|mixed|pool|splash|gif]` writes `out/nf_render/`
(smoke_ball.png, smoke_ball_nonet.png, plume.png, mixed.png, pool.png, splash.png, plume_orbit.gif). Reviewed by eye through several iterations
(density, sun side, water colour, particle jitter, wider splat kernel for the pool).

## Not done / limitations

* Foam / spray look for low-density particles: not implemented (droplets are just the iso-surface of the same field).
* Liquid: refracted and reflected rays see sky, ground and colliders only (no liquid-in-liquid reflections, no smoke seen through water); no caustics;
  liquid shadow on the ground is a constant optical depth per metre, not per-species. Species affect absorption/in-scatter only through a nearest-cell lookup.
  Particle-scale bumps are visible on a lattice or jittered pool; the `kernel` setting is the only smoothing (no anisotropic kernels, no surface blur pass).
* A camera inside the liquid is not handled. Ground is only hit from above. Colliders are axis-aligned boxes, spheres, capsules; reflection is one bounce.
* Volume and liquid can be in the same render, but the smoke is only marched along primary rays up to the first surface (liquid or opaque).
* No temporal accumulation / denoising; 1 spp volume shows jitter noise, use `samples` (4 is clean at 128^3).
* The network was trained on a cube lit by one distant light; boxes of very different aspect, per-cell colour and strong anisotropy are outside its training distribution (same as the plugin).
* Nothing compares the network's multiple scattering against a reference path tracer here; only parity with the CPU evaluation and sanity (non-negative, switchable) are tested.
* Tone map is a fixed ACES-like curve with an exposure multiplier; no bloom.

## Liquid look (2026-12-21, `Renderer::look: LiquidLook`, all defaults off = the old density iso-surface, tests unchanged)
* Mean-position surface (`mean_position_r0` in particle spacings, e.g. 0.66): the splat also accumulates the kernel-weighted offset to the particles; the field is `r0 - |c - xbar|` (positive inside, iso 0).
  A flat sheet of particles gives a flat surface (lattice bumps average out), a one-particle sheet keeps ~1.4 spacings thickness instead of vanishing, a lone particle is a sphere of radius r0. For a lattice
  half-space the mean sits 0.19 spacings deeper than the surface (R = 2.6 spacings), so r0 = 0.5 + 0.19 ~ 0.66-0.69 puts the surface on the geometric boundary (computed offline for a lattice, not a rendered test).
  `blur_passes`/`blur`: narrow-band 6-neighbour blur (|f| < 2 r0). Not anisotropic kernels: curvature-adaptive smoothing is not done.
* `mirror_walls` bit mask: particles near a closed wall are also splatted mirrored, so the liquid meets the wall flat; the box-face normal is exact where a ray enters or leaves through a face.
* Aux channels in the field buffer (cells 1..2 of 3): kernel speed (needs `Renderer::liquid_velocity`, the sim's velocity buffer) and density normalised to rest (aeration).
* `foam`, `foam_speed`: surface whitening from speed x aeration x noise (an approximation, not a bubble/air model). `glint`: sun highlight (Blinn, exponent 500). `caustics`: an **approximation, not photon mapped**:
  for a ground point under the liquid find where the sun ray leaves the surface, refract the sun through that point and four neighbours (5 cells apart, normals from a 3-cell stencil), gain = ground area of
  the flat-surface case / ground area with the real slopes, faded out below 10 cells of depth. Ground-only; it multiplies the soft liquid shadow.
* Ground shadow: sun march 96 jittered samples (was 20, visible 10 cm banding). Floors: no interface within 0.8 cells of the ground.
* Cost (4090, shared): the splat with kernel 2.6 spacings and ~4.5 M particles, 800x450 4 spp, caustics+foam on: 90-150 ms per frame including the splat, readback of nothing.
