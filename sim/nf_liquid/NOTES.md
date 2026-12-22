# nf_liquid

GPU FLIP/PIC liquid on the MAC grid of `nf_solver` (contract: `../DESIGN.md`). Everything below comes from a test or a
measurement on this machine (RTX 4090, wgpu 30 / Vulkan, release build). The GPU was shared with other agents.

## Layout
| file | what |
|---|---|
| `src/config.rs` | `LiquidConfig`, `LiquidSpecies` (density, viscosity, colour, absorption), `LiquidEmitter`, `Substeps`, `shape_sdf` |
| `src/kernels.rs` | own kernel registry (sections of `shaders/liquid.wgsl`), one parameter arena per step, bind-group cache |
| `src/system.rs` | `LiquidSystem`: pool, seeding, `step(dt)`, accessors, `time_stages` |
| `src/scenes.rs` | six scenes (`scenes::names()`, `scenes::build`) |
| `shaders/liquid.wgsl` | p2g, normalize, cells, push, extrap, faces, visc, g2p, spawn |
| `tests/liquid.rs` | 10 asserting tests; `examples/bench.rs` (renders: `nf_final/examples/render_scenes.rs`) |

## Algorithm (one encoder and one submit per `step`, no blocking readback)
Per sub-step: clear grid (`clear_buffer`), spawn emitters, **P2G** (trilinear weights, i32 fixed-point atomics, scale 2^16: bit-exact
independent of thread order), face velocity = momentum/weight, **cells** (label FLUID where a particle is, SOLID from collider SDFs, else
AIR; per-cell density/viscosity from the per-species splat; normalised density `cn`), density-correction field, **extrapolation**
(3 layers, in place by layer mask), **faces** (beta = rho_ref/mean rho, wall velocities, saved pre-force velocity for FLIP, gravity),
optional implicit Jacobi viscosity (20 iterations, only if a species has viscosity > 0), `nf_solver::Projection` (warm start, 2 x V(2,2)),
**G2P** (FLIP 0.97 / PIC rest), RK2 advection, density correction, domain and collider collisions (push out to 0.6 cell, remove
relative normal velocity), kill outside open sides. Emitters spawn into a ring of dead slots (rate x dt computed on the CPU).
Colliders are `nf_solver`'s `ColliderTable` (one pose per sub-step: kinematic ones move by `velocity * dt` on the GPU). **cull_fill** drops
appended particles that start within the margin of a collider, once, before the first sub-step, so a fill needs no colliders on the CPU. `Substeps::Adaptive` reads the max speed back one step late
(non-blocking); `Fixed(n)` is deterministic. Affine (APIC) transfer is **not** done: FLIP with a PIC blend.
Gravity acts in full on liquid faces; densities enter only through beta (so 1:3 liquids layer).

## Bugs found in nf_solver (fixed, regression test `multigrid_contracts_with_interior_air`)
The coarse labels (then `coarsen_label.wgsl`, now the label half of `coarsen.wgsl`) made a coarse cell FLUID when any child was FLUID. With interior AIR (free surface) the plain V(2,2) cycle then
multiplied the residual by ~10 per cycle (residual/|D| 0.07, 0.51, 4.8, 46, 448, 4.4e3 ...), so warm-started liquid steps exploded
(q to 1e33 in 10 steps). `coarse_damp` 0.5 only slowed the growth. Fix (one line): AIR if any child is AIR. Now 1.7e-2, 2.6e-3, 5.9e-4,
1.6e-4 ... (factor ~0.25 per cycle). The old behaviour is only reachable with interior AIR cells, so the gas scenes are unchanged
(all 16 nf_solver tests pass). `Projection::coarse_damp` default 0.9 left alone; the liquid sets 1.0 (best here: 8 cycles 1.4e-6 vs 3.0e-6).

## Test results (`cargo test -p nf_liquid --release -- --nocapture`, 9 pass, ~13 s)
* (a) interior AIR, 32^3, pool + floating blob + solid ball + ledge, max|div after|/max|D| in fluid cells: Exact 7.5e-7 (1:3 layers 8.1e-7),
  2xV(2,2) 5.3e-3 (6.5e-3), 4xV(2,2) 5.7e-4 (7.0e-4), RBGS 200 sweeps 2.7e-4 (8.1e-5); q exactly 0 in every non-fluid cell.
* (b) sloshing tank 64x32x16 (114,656 particles), 500 steps: alive count constant at every check, worst volume-estimate drift 0.17 %
  (limit 2 %). With the density correction at threshold 1.0 the drift was +1.5 % then -3.3 % (see log): default threshold is now 1.25.
* (c) hydrostatic pool 32x32x16, H = 0.4 m: max particle speed 0.0074 m/s = 0.0037 sqrt(gH) (limit 0.05); mean top-particle height 0.3981 vs 0.4 (-0.08 cell).
* (d) dam break (h0 0.6, dam width 0.6, 73,728 particles, dx 0.025): Ritter 4.852 m/s; fitted front speed (t 0.2-0.55) 4.012 m/s, **ratio 0.827** (limit 0.75-1.25).
  Distance ratio at t = 0.2/0.4/0.6: 0.36/0.57/0.68 (collapse transient, still accelerating: instantaneous 4.45 m/s = 0.92 at t 0.5-0.6).
* (e) 4 colliders (box, sphere, capsule, moving sphere), 107,279 particles, 200 steps: min collider distance 0.011 m = 0.44 cell (>= 0).
* (f) water + 3x denser liquid side by side, 8 s: medians heavy 0.123 / light 0.382 (ideal 0.125 / 0.375), heavy particles above the light median 0.15 %,
  medians stable to < 0.25 cell between t = 5 and 8 s. The interface is still wavy (95th percentile of heavy 0.263, 5th of light 0.241; ideal 0.25) and max speed 0.82 m/s at 8 s: internal waves decay slowly (inviscid).
* (g) honey (nu 0.25 m^2/s) vs water, dam break: front speed 2.34 vs 3.88 m/s, **ratio 0.60**; distance travelled at t=1 s 0.74 of water's.
  (nu 0.08 with 10 Jacobi iterations gave only 0.79: too weak, and 10 iterations do not converge for k > 1.)
* (h) two runs of a 150-step dam break: counts 40,960 = 40,960, centre of mass identical, positions **bit-identical** (fixed-point P2G, deterministic projection).

## Visual iteration log
1. First render of the dam: left tank wall filled the picture and the pool read as a hazy cube; removed the side walls (back wall only), moved the camera to the front.
2. Pool surface showed particle-scale bumps; splat kernel 2.0 -> 2.8 spacings (render parameter `kernel`, nf_render untouched). Better, a little ripple remains.
3. Density correction (threshold 1.0, 0.25) clumped particles at walls after the wave broke (4 % of cells > 1.3 of seeded density at step 500; without it 0 %) and
   inflated the volume 1.5 %: threshold 1.25 (it then never fires in calm scenes, only as a safety net).
4. Ball splash: first the ball entered a deep pool at 2.6 m/s and only a dimple came back; dropped from 1.3 m at ~4 m/s with a bigger ball (r 0.17) and less drag: a small central jet, **no crown**.
Accepted by eye: dam against column and box (bore wraps the column, splashes on the far wall), pour into tank (churning but plausible), steps, pillars + ramp, water/honey (honey sinks, thicker, amber).
Not accepted / weak: the ball splash crown, thin sheets and droplets are blobby at 2.5 cm cells, free surface has residual ripples.

## Scenes / output (`out/nf_liquid/<scene>.gif` 640x360 50 frames looping, `<scene>/frame_NNN.png` 960x540, 4 spp)
`dam_column_box`, `pour_ball_tank`, `slosh_steps`, `dam_pillars_ramp`, `ball_splash`, `water_honey_pour`. 100-350k particles, 11-15 ms simulation per frame (5-6 steps x 2 sub-steps), render ~45-90 ms/frame.
Render command: `cargo run -p nf_final --release --example render_scenes -- [scene|all] [--png-every K]`.

## Timings (`examples/bench.rs`, wall clock per stage incl. submit overhead, GPU 93 % busy with other agents: provisional)
Dam (45 % x 60 % of the tank) after 40 steps, ppc 8, one sub-step, water only (the viscosity stage does not run: its 0.1 ms is an empty submit):
| grid | particles | p2g | grid kernels | projection 2xV(2,2) | g2p | sub-step |
|---|---|---|---|---|---|---|
| 64^3 | 566k | 0.61 | 0.15 | 0.67 | 0.21 | 1.73 ms |
| 128x64x64 | 1.13 M | 1.02 | 0.16 | 0.65 | 0.25 | 2.16 ms |
With 1xV(2,2): 1.39 / 1.95 ms. Cost scales with particle count (p2g ~ 48 atomics per particle, g2p ~ 50 reads) plus the grid
(cells x projection cycles); a step = substeps x this. Honey adds 20 Jacobi sweeps (not measured).

## Limitations / not done
* No APIC; the free surface is the plain Dirichlet q=0 at air cell centres (no ghost-fluid), so the surface is first order; residual
  surface noise. Liquid with no AIR cell at all (closed, full) is singular and unsupported (`singular = false`).
* Droplet/sheet detail is limited by the cell size; no foam, no surface tension. Viscosity is explicit-wall free-slip. Emitted particles may overlap colliders.
* Seed before stepping; emitter pool is a ring (needs capacity for what is emitted before slots recycle). Max 256 colliders by default (`max_colliders`), 16 emitters, 8 sub-steps, 4 species.
* The `helio-architecture` skill was not loaded: no Helio / plugin crate was touched (standalone `sim/` workspace only).

## Hero visual-validation cycle (2026-12-21)
Scenes: `src/hero.rs` (7 scenes, 27 particles per cell, 1-2 cm cells, 1.0-3.2 m domains). Driver: `nf_final/examples/liquid_hero.rs`
(`cargo run -p nf_final --release --example liquid_hero -- <scene|all> [--frames N] [--png-every K] [--no-debug] [--no-caustics|--no-foam|--no-glint|--no-mirror] [--r0 X] [--blur-passes N] [--classic]`).
Output `out/liquid_hero/<scene>/`: `<scene>.gif` (800x450, 4 spp, 100 frames), `<scene>_debug.gif` (1280x720, 2x2 panels: lit render, particle speed, pressure
slice, top-down surface height, plus a stats strip), PNG every 10th frame (`beauty_NNN.png`, `debug_NNN.png`). `--classic` renders the old density iso-surface for comparison.
Renderer side is in `../nf_render/NOTES.md` ("Liquid look"). New sim knob: `LiquidConfig::seed_jitter` (default 1 = unchanged; hero scenes 0.3).

Iteration log (what looked wrong -> what changed):
1. Pool surface rippled and the tank walls shimmered, already at t=0. Two causes: (a) seeding with 16 ppc keeps a random 16 of 27 sub-cells (cell-sized clumps) and full jitter -> hero scenes use 27 ppc
   (full 3^3 lattice) and `seed_jitter` 0.3 with `flip_ratio` 0.95; (b) the field is cut at a closed wall, its gradient across the wall is zero, so the wall normal was noise ->
   mirror images of the particles across closed walls in the splat plus an exact box-face normal at entry and exit.
2. Checker edges seen through the water were sawtooth-shaped, always on one side: the sun-shadow march had 20 samples over the whole box (10 cm steps) -> 96 jittered samples; the refracted ray left
   the liquid through the box wall with the noisy field normal -> `liq_exit_normal`; rays reaching the floor were bent by a spurious interface in the last half cell above it -> `at_floor` test.
3. Speckled caustics under the pool: the sun ray left through a side wall and the surface slope was read at particle scale -> no lens within 3 cells of a wall, wider normal stencil (3 cells), probe offset 5 cells,
   fade to 1 below ~10 cells of water depth (thin films have no usable lens), gain clamped 0.5-3.
4. Ball splash (before: 1.3 m drop, r 0.17, 2.6 m/s into 0.4 m: a dimple, no crown, in a 1.6 m slab seen from the front). First tries made things worse in a useful way: 6.5 m/s shredded the sheet to
   salt-and-pepper spray (1 px = 1.5 mm, a particle is 2.5 px), 4 m/s with r 0.1 into a 0.26 m pool keeps a coherent crown of spikes (frame 14) and a rebound jet that rises ~25 cm (frame 24).
   The camera had to go up (30 degrees down): from the front the splash sat behind the front tank wall.
5. Foam first read as snow (uniform white on every fast thin region, 0.92 opacity). Now speed x aeration x low-frequency noise, capped 0.8, speed ramp 0.35-1.1 of `foam_speed`, so rims and spray whiten and sheets stay clear.
6. Collider colours were clipped to white (albedo 0.55 + 3.2 irradiance): albedo 0.15-0.30, sun 2.6. Back wall of the old scenes (the flat white backdrop) is gone: no wall, a dark/mid checker floor and the sky.
   Water colour: absorption [3.2 .85 .4]/m, in-scatter [.05 .17 .22]: a 0.3 m pool goes teal, a 1 cm film stays clear (physically right; it is the reason shallow dam fronts look glassy).
7. Grating first read as a solid slab (4 cross bars + tight spacing): 7 bars, 4.5 cell gaps.
Known weak: see the report at the end of the task (thin crown still breaks into droplets at 1 cm cells; far-field foam is speed-driven, not an air-entrainment model; no bubbles).
Final run (`out/liquid_hero_run2.log`), 4090 shared with another agent, sim ms is wall time per step with a sync after each frame, 3 sub-steps per step:
ball splash 4.49 M slots, 100x80x64, 20.7 ms/step; dam+pillars+ramp 1.47 M, 160x56x64, 10.6; grate pour 1.96 M, 96x80x64, 10.6; waterfall+rocks 3.47 M, 128x80x64, 17.0;
slosh tank 4.50 M, 128x64x48, 19.5; wave+column 1.89 M, 160x48x48, 10.5; layers (honey/water/oil + ball) 4.39 M, 96x64x48, 23.8. Beauty render 74-160 ms/frame, the debug sheet (readbacks + CPU panels) 150-330 ms/frame.
Still weak: shallow films (wave scene, dam fronts) show a fine comb/hatch along the front wall and on the film (refraction of the sim's cell-scale ripple, not a shader bug found); the crown above ~5 m/s impact is
spray, not a sheet, at 1 cm cells; foam is speed/aeration driven (no air entrainment, no bubbles); the pressure panel is derived from q (p = -q rho dx / dt_sub) and clips above rho g 0.55 H; the debug GIFs are 1280x720 (12-19 MB).
Tests after the changes: nf_render 10/10, nf_liquid 9/9 + 2/2 (the quality timing test failed once while the GPU was loaded by a render and passed on rerun).
