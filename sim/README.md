# Neural Fluids solver

A real-time, GPU-resident fluid simulator and renderer for generic fluids: smoke and gases, mixtures of
fluids with different densities, and free-surface liquids with different densities and viscosities. It
runs headless (compute shaders only, no window), is built on wgpu 30 and WGSL, and lives in this
directory as its own small Cargo workspace (`sim/`, builds in seconds, no engine needed).

Everything in the GIFs and charts below comes from this code: every frame is a real simulation step
rendered by the crate's own renderer, and every number was measured by a program in this directory
(`nf_final`) on an RTX 4090 / Ryzen 9 9950X3D. Nothing here is a mock-up.

> **Read this first: where "neural" earns its place and where it does not.**
> The simulation core is a classic, carefully optimised grid solver (multigrid pressure projection).
> We built and trained the learned components, measured them against that core on real solver
> states, and report what happened:
>
> | learned component | verdict (measured) |
> |---|---|
> | **Learned pressure projection** (3D U-Net + smoothing sweeps), [details](nf_neural/RESULTS.md) | **Does not beat multigrid** on real states at equal GPU time. It beats 16 plain red-black Gauss-Seidel sweeps, and wins only on synthetic 1000:1 density-contrast cases. Shipped as an opt-in mode, **not** the default. |
> | **Learned detail upscaler** (coarse sim to 2x/4x finer density), [details](nf_upres/RESULTS.md) | Helps a little: the round-2 2x net is 12.5 percent lower L1 than cubic interpolation on held-out nudged pairs (almost all from sharp wind-pillar scenes; 1-5 percent on smoke, worse on Rayleigh-Taylor). It does not recover turbulence the coarse sim never had. Opt-in. |
> | **Learned multiple-scattering network** (12-16-16-2 MLP from the earlier plugin, in the volume renderer) | Used as is; GPU/CPU parity tested, on/off switch measured (15-35 percent of render time). No comparison to a reference path tracer exists yet. |
>
> The default configuration is therefore the fast, accurate classical path; the learned parts are
> settings you can turn on, each with its measured cost and error.

## Gallery

All 480x270 loops are real simulations. Gas scenes run on 96-128 cubed grids with the Faithful preset; liquids are
GPU FLIP with 1.5-4.5 million particles.

| | |
|---|---|
| ![plume](docs/images/anim/plume_sphere.gif)<br>**Smoke plume flowing around a sphere** | ![rt](docs/images/anim/rayleigh_taylor.gif)<br>**Two-fluid Rayleigh-Taylor mixing (slow motion, orbiting camera)** |
| ![pour](docs/images/anim/gas_pour.gif)<br>**Heavy gas pouring down steps and through pillars** | ![pillars](docs/images/anim/pillar_wind.gif)<br>**Wind through a grid of pillars** |
| ![hot](docs/images/anim/hot_plume_box.gif)<br>**Hot buoyant plume rolling up past a box** | ![rings](docs/images/anim/vortex_rings.gif)<br>**Two vortex rings colliding** |
| ![wake](docs/images/anim/sphere_wake.gif)<br>**A sphere dragged through smoke (moving collider)** | |

### Liquids: splashing over, around and through things

| | |
|---|---|
| ![waterfall](docs/images/anim/hero_waterfall_rocks.gif)<br>**Waterfall over rocks into a pool (3.5 M particles)** | ![splash](docs/images/anim/hero_ball_splash.gif)<br>**Ball dropped into a pool: crown and rebound jet (4.5 M)** |
| ![dam](docs/images/anim/hero_dam_pillars_ramp.gif)<br>**Dam break through a pillar field and up a ramp (1.5 M)** | ![grate](docs/images/anim/hero_grate_pour.gif)<br>**Water poured through a grating (2.0 M)** |
| ![slosh](docs/images/anim/hero_slosh_tank.gif)<br>**Sloshing tank with obstacles (4.5 M)** | ![wave](docs/images/anim/hero_wave_column.gif)<br>**A wave wrapping two columns (1.9 M)** |
| ![layers](docs/images/anim/hero_layers.gif)<br>**Honey, water and oil, stirred by a falling ball (4.4 M)** | |

### Debug views

Every scene can also render a panel view straight from the solver state: the lit render beside speed,
vorticity, pressure, divergence and density slices, with colour bars and a stats strip.

![Rayleigh-Taylor debug view](docs/images/anim/rayleigh_taylor_debug.gif)

| | |
|---|---|
| ![](docs/images/anim/hero_waterfall_rocks_debug.gif) | ![](docs/images/anim/hero_ball_splash_debug.gif) |
| ![](docs/images/anim/plume_sphere_debug.gif) | ![](docs/images/anim/hot_plume_box_debug.gif) |
| ![](docs/images/anim/gas_pour_debug.gif) | ![](docs/images/anim/pillar_wind_debug.gif) |
| ![](docs/images/anim/vortex_rings_debug.gif) | ![](docs/images/anim/sphere_wake_debug.gif) |

Stills: [Rayleigh-Taylor](docs/images/debug/rayleigh_taylor_debug_0099.png) ·
[plume](docs/images/debug/plume_sphere_debug_0099.png) ·
[waterfall](docs/images/debug/hero_waterfall_rocks_debug_070.png) ·
[splash](docs/images/debug/hero_ball_splash_debug_030.png). The captions, grids, particle counts and step costs for
every image are in [`docs/images/MANIFEST.md`](docs/images/MANIFEST.md).

## What is in the box

| crate | what |
|---|---|
| [`nf_core`](nf_core) | headless wgpu device, buffers, read-back, GPU timestamp timer |
| [`nf_solver`](nf_solver) | MAC-grid solver: species mixtures, advection, colliders, projection (Jacobi, red-black Gauss-Seidel, multigrid V/W, exact PCG, neural), quality settings, scenes |
| [`nf_liquid`](nf_liquid) | FLIP/PIC particle liquid on the same grid and projection, emitters, species, hero scenes |
| [`nf_render`](nf_render) | headless renderer: volume march with the learned scattering network, particle liquid surface, colliders, sky, PNG/GIF |
| [`nf_neural`](nf_neural) | CPU trainer for the pressure network (operator, CG ground truth, datasets, backprop, Adam) |
| [`nf_upres`](nf_upres) | learned conservative detail upscaler: data generation, training, GPU kernel |
| [`nf_report`](nf_report) | chart library (SVG + PNG), GIF assembly |
| [`nf_showcase`](nf_showcase), [`nf_final`](nf_final) | the gas showcase scenes with debug views; the final benchmark and asset pass |

Design contract and conventions: [`DESIGN.md`](DESIGN.md). Every crate has its own `NOTES.md`/`RESULTS.md`
with the iteration log and the limitations found.

## How it works

### Grid and fluids

* A staggered (MAC) grid: velocities on cell faces, everything else at cell centres. Cell labels are
  AIR (pressure fixed at zero: free surface or open boundary), FLUID, SOLID.
* **Generic fluids.** A fluid description has up to four species, each with its own density, viscosity,
  extinction, colour and dissipation, plus the ambient gas. Cells hold species volume fractions;
  the cell density is their mixture. Gravity acts uniformly and the *variable-density* pressure
  projection does the rest, so heavy fluid sinks through light fluid, layers settle, and smoke lighter
  or heavier than air rises or pours, with no per-fluid special cases.
* **Colliders** are analytic spheres, boxes and capsules (256 by default), static, moving or spinning; faces touching a
  collider carry its velocity there (`v + w x r`, free slip), so flow wraps around obstacles and a dragged sphere leaves a wake.
* Advection is MacCormack with a min/max limiter for species and semi-Lagrangian for velocity (the
  default; velocity MacCormack gave grid-scale stripes in our plume scene), with CFL sub-stepping.
  BFECC, RK3 tracing and limited cubic are opt-in options.

### Pressure projection

The projection solves `A q = D` for the variable-coefficient Poisson problem (`q = dt/dx * p`, face
coefficients `beta = rho_ref/rho_face`, zero on walls). The default is a geometric multigrid V-cycle
(two cycles, warm-started from the previous step), with red-black Gauss-Seidel and Jacobi smoothing, W-cycles
for hard coefficient patterns, and an exact CG solver used as ground truth in the tests.

Measured per-cycle multigrid convergence factors:

| case | V(2,2) | W (1 level) | W (2 levels) |
|---|---|---|---|
| constant coefficient | 0.165 | 0.109 | |
| layered 1:100 | 0.183 | 0.153 | |
| checkerboard 1:100 of 8-cell blocks | 0.685 | 0.262 | 0.150 |

![Multigrid convergence](docs/images/charts/mg_convergence.png)

### Liquids (FLIP)

Particles carry position, velocity and a species id. Each step: particles to grid with fixed-point atomic
scatter, label building (FLUID where particles are, AIR elsewhere), gravity, per-species viscosity (implicit
Jacobi diffusion for thick liquids), the same projection with AIR cells as the free surface, velocity
extrapolation into air, grid back to particles (FLIP blend, default 0.97), RK2 advection with collider
collision, and a density-correction push that prevents volume loss and clumping. Emitters recycle a
particle pool. Liquids of different density layer through the splatted cell density.

### Rendering

Compute-only. Volumes are ray-marched with shadow marching, a Henyey-Greenstein phase function and the
learned multiple-scattering network added on top of single scattering. Liquids are splatted from the
particles into a smooth field and ray-marched as an iso-surface with Fresnel, one refraction/reflection bounce,
depth-dependent absorption, foam and spray, sun glints and an approximate ground caustic. The
approximations are stated in [`nf_render/NOTES.md`](nf_render/NOTES.md).

## The neural parts, measured

### Learned pressure projection

A fully convolutional 3D U-Net (4 levels, 3x3x3 convolutions, 39.6 k parameters, 3 480 multiply-adds per
cell) predicts the pressure from the divergence, the face coefficients, the cell labels and the previous
step's pressure; a few Gauss-Seidel sweeps polish it. It was trained from scratch in pure Rust on the
CPU against conjugate-gradient ground truth (supervised loss plus residual loss), then fine-tuned on 414
projection states dumped from the real gas and liquid solver. The GPU kernel matches the CPU reference to 7.5e-6
(budget net) and 2.6e-5 (large net).

Result on real solver states: **it loses to multigrid at equal GPU time.** At 128 cubed the net alone costs 1.03 ms
(1.20 ms inside the projection stage); one multigrid V(2,2) cycle costs 0.65 ms for the whole stage and leaves less error
(re-measured on the fused build, three interleaved passes; [`nf_solver/NEURAL_RESULTS.md`](nf_solver/NEURAL_RESULTS.md)). The best
learned net of round 2 (3 588 multiply-adds per cell, with a residual input channel) matches one V-cycle of accuracy and takes about
1.3 ms with its two sweeps, about twice the V-cycle's time; the 470 and 825 nets are less accurate.

![Projection accuracy vs cost at 128 cubed](docs/images/charts/projection_pareto_div_128.png)

The net does win in one regime: synthetic cases with 1000:1 density contrast, where net plus one V-cycle beats two
V-cycles at the same time (median residual 0.19 at 0.25 ms against 0.82 at 0.21 ms; three V-cycles reach 0.19 at 0.31 ms). Real states in our scenes reach a density ratio of about 3, so they never get there. If your
content has extreme contrast, `ProjectionKind::Neural` is there to try. Full tables, failure modes and the
training setup: [`nf_neural/RESULTS.md`](nf_neural/RESULTS.md), [`nf_solver/NEURAL_RESULTS.md`](nf_solver/NEURAL_RESULTS.md).

### Learned detail upscaler

Simulate coarse, reconstruct finer for rendering. The network predicts a residual over a cubic baseline from
the coarse density (and velocity), then each coarse cell's children are rescaled so their mean equals the coarse
value exactly (mass is conserved to rounding), clamped non-negative and zero inside solids.

* On held-out nudged pairs the round-2 2x net (`p2_h16x2_m0`) is 12.5 percent below cubic L1 error pooled (the round-1 net,
  `up2x.nfw`, gets 11.4 percent on the same pairs); the gain is concentrated in
  sharp wind-pillar scenes (-69 percent) and is 1-5 percent on smoke, hot plumes and vortex rings; it is worse on
  Rayleigh-Taylor (+1.9 percent).
* Against an independent high-resolution run it restores more of the energy above the coarse grid's Nyquist (0.75 of
  the true amount versus 0.64 for cubic) but not the true spectral slope. It cannot recreate fine curls the coarse
  simulation never contained: the detail it adds is statistically plausible, not physically derived.
* Cost on the GPU (re-timed 2026-12-21, three interleaved rounds, medians, wall clock with 25-40 percent desktop load on the GPU):
  round-2 2x 2.02 ms (64 to 128), round-2 4x 0.89 ms (32 to 128); the round-1 nets in the same rounds 1.85 ms and 0.91 ms; a cheaper
  2x net (`r2_h8x2`) 0.71 ms, a cheaper 4x net (`r4_h8x2`) 0.46 ms. Frame-to-frame change is about 4 percent higher than cubic.
* Nothing loads a learned upscaler by default: `ScaledFluid::new` uses `TrilinearUpsampler`, no learned type implements the
  `Upsampler` hook yet, and the engine builds neither. `up2x.nfw` / `up4x.nfw` are copies of the round-1 nets.

![Upscaler error vs cost](docs/images/charts/upscaler_pareto.png)

So: a small opt-in quality bonus, not the way to a thousand frames per second. Details: [`nf_upres/RESULTS.md`](nf_upres/RESULTS.md).

## Performance

All numbers: RTX 4090, release build, GPU timestamps for stage times, pipelined submits for fps, median of at least
100-200 steps, configurations alternated. Raw data and method: [`nf_final/NOTES.md`](nf_final/NOTES.md); each CSV in
`out/bench_final/` records the GPU utilisation before and after. **Conditions of the 2026-12-21 run:** the desktop kept
the GPU at 25-50 percent utilisation from other processes (the earlier pass had 2-5 percent), so the absolute tables below
are somewhat slower than the earlier ones, most at 96 cubed and above. What this pass changed is measured by an
interleaved A/B of the two builds under the same conditions (next section), not by comparing tables across days.

### Simulation step (plume with a sphere, simulation only)

| | 64 cubed | 128 cubed | 160 cubed |
|---|---|---|---|
| Jacobi 8 | 0.190 ms, 3 660 fps | 1.38 ms, 642 fps | 3.95 ms, 250 fps |
| red-black GS 16 | 0.252 ms, 3 367 fps | 2.37 ms, 396 fps | 7.11 ms, 138 fps |
| **multigrid 1 x V(2,2)** | 0.296 ms, 2 854 fps | 1.70 ms, 502 fps | 5.49 ms, 197 fps |
| **multigrid 2 x V(2,2) (default)** | 0.444 ms, 1 920 fps | 2.50 ms, 386 fps | 6.37 ms, 153 fps |
| learned net + 2 sweeps | 0.360 ms, 2 331 fps | 2.50 ms, 385 fps | 5.77 ms, 170 fps |
| exact CG | 7.65 ms, 119 fps | 28.2 ms, 35 fps | 70.4 ms, 14 fps |

The default at 128 cubed measured 1.91 ms (GPU) and 2.14 ms per pipelined step in the A/B below and 2.06 ms in the stage
breakdown; the 2.50 ms of this table ran while other processes held the GPU at 32 percent.

![Simulation frame rate vs grid size](docs/images/charts/step_fps_vs_grid.png)

Where the time goes at 128 cubed (multigrid, 2 cycles, each stage its own submit): projection solve 0.98 ms, velocity
advection 0.21, species advection 0.23, forces (vorticity confinement) 0.17, cell/face rebuild 0.31, gradient with the
max-velocity reduction 0.12, divergence 0.03.

![Stage breakdown at 128 cubed](docs/images/charts/stage_breakdown.png)

### What a step costs the CPU, and the dispatch fusions of 2026-12-21

`nf_final cpu` records one step through a counting encoder and times the CPU side of a pipelined loop (at most two
submissions in flight). Interleaved A/B of the build before and after this pass, 3 rounds each, medians:

| | gas 64 cubed | gas 128 cubed | liquid 64 cubed (0.57 M) | liquid 128 cubed (4.5 M) |
|---|---|---|---|---|
| dispatches per step | 82 -> 77 | 104 -> 98 | 158 -> 154 | 202 -> 196 |
| CPU: record (`encode_step`) | 18 -> 17 us | 23 -> 22 us | 45 -> 44 us | 112 -> 109 us |
| CPU: `finish` (wgpu validation, tracking, barriers) | 135 -> 133 us | 218 -> 198 us | 438 -> 430 us | 594 -> 568 us |
| CPU: `submit` | 25 -> 24 us | 34 -> 34 us | 40 -> 40 us | 64 -> 73 us (noise) |
| GPU per step (timestamps) | 0.58 -> 0.48 ms (best rounds) | 2.38 -> 1.91 ms | 2.47 -> 2.36 ms | 14.8 -> 14.4 ms |
| pipelined wall per step | 0.66 -> 0.54 ms | 2.40 -> 2.14 ms | 3.33 -> 3.23 ms | 19.5 -> 19.3 ms |
| loop: render + one step every frame | 472 -> 498 fps | 168 -> 174 fps | 208 -> 211 fps | 33 -> 33 fps |
| loop: render every frame, sim 60 Hz | 749 -> 754 fps | 319 -> 326 fps | 554 -> 556 fps | 11 -> 11 fps |

Synced timestamps at 64 cubed swing 2-3x with the GPU clock state; the pipelined row is the reliable one there. Every
fusion kept the result bit for bit (13 fingerprinted cases, `nf_final fingerprint` / `fpcmp`); each is listed with what it
saved in [`nf_solver/NOTES.md`](nf_solver/NOTES.md) ("Dispatch fusions"). The gain is mostly GPU time: the max-velocity
reduction moved into the gradient kernel, the cell-centred velocity folded into the vorticity kernel (its 16 bytes per
cell are gone), one coarsening dispatch per level pair, and a coarse solve that reads each thread's stencil once instead of
on every one of its 64 half sweeps (projection 0.45 -> 0.34 ms at 64 cubed; 0.39 -> 0.32 ms in the liquid at 64 cubed).
The liquid barely moves because particle-to-grid and grid-to-particle are most of its step (below).

**What this measured about the old explanation.** The previous version of this section said the whole loop was limited by
per-step CPU submission and driver cost. The measurement says otherwise: recording a step costs 17-110 us, `finish` and
`submit` 0.15-0.65 ms, the loop keeps the CPU busy 0.3-1.0 ms per frame and otherwise waits for the GPU, and the sim alone
runs within 10-30 percent of its GPU time. The gap between the "sum of GPU milliseconds" prediction and the measured loop
came from the frame model timing the render on an empty field (its state blend had never run: 0.30 ms instead of
1.4-3.6 ms on the real plume at 128 cubed); `nf_final frame` now fills the blend first. At 128 cubed the loop is limited by
the volume render of the simulated field, then by the step. Built, measured and removed because they did not help: the
bottom two multigrid levels in one workgroup, a red-black sweep pair in one dispatch, one dispatch for the three velocity
components, and a binned (shared-memory) particle-to-grid; details in `nf_solver/NOTES.md`.

### Rendering (960x540, 1 sample per pixel, GPU ms)

| volume | 64 cubed | 128 cubed |
|---|---|---|
| plume, network on | 0.35 | 0.65 |
| dense smoke ball, network on | 0.77 | 1.48 |

At 1920x1080 the plume is 0.60 / 1.02 ms and the smoke ball 2.14 / 3.99 ms. Turning the scattering network off saves
15-35 percent. The classic liquid look costs about 2.2-2.7 ms at 0.5 to 2.7 M particles; the *hero* look (mean-position
surface, foam, caustics, 96 shadow samples) costs 19 / 33 / 77 ms at 0.46 / 0.91 / 2.7 M, so it is for offline
and cinematic use, not a 60 fps budget.

These are procedural fields. The simulated plume costs more: 1.3 ms at 64 cubed and 3.2-3.6 ms at 128 cubed (extinction
volume, `nf_final cpu`), 0.8 / 1.4-1.6 ms as the blended species field of the frame model, because the march does more
work in the real plume's density.

![Render cost](docs/images/charts/render_cost.png)

### Liquid step

FLIP sub-step, Faithful preset: 0.78 ms at 0.28 M particles, 1.1 ms at 0.48 M, 2.1 ms at 1.1 M, 3.9 ms at 2.2 M, 6.1 ms at
3.8 M (this run's GPU was shared, see above; the earlier, quieter run measured 0.73 / 1.0 / 1.9 / 3.3 / 5.3 ms). Cost grows
with particle count for the particle-to-grid and grid-to-particle passes and with cell count times projection cycles for
pressure: at 3.8 M particles a sub-step is particle-to-grid 4.0 ms, grid-to-particle 2.5, grid 0.56, projection 0.63.
Particle-to-grid is the largest single cost in the solver and is not improved here: accumulating each workgroup's
particles in shared memory first (fixed-point sums, so exact) and spreading a cell's particles over different lanes both
measured the same within noise.

![Liquid sub-step cost](docs/images/charts/liquid_substep.png)

### How fast can the whole loop run?

Measured by running the loop: the simulation steps at 30, 60 or 120 Hz, the renderer runs every frame (960x540, 1 sample per
pixel), `step_blended` interpolates the density between the last two simulation states. Pipelined, no window or
present, so this is the engine-side cost only:

| | sim 30 Hz | sim 60 Hz | sim 120 Hz |
|---|---|---|---|
| 128 cubed, Faithful | 326 fps | 248 fps | 184 fps |
| 128 cubed, Faithful, render scale 0.5 | 561 | 489 | 396 |
| 128 cubed, Fastest preset | 839 | 848 | 758 |
| 128 cubed, Fastest, render scale 0.5 | 1 108 | 1 119 | 964 |
| 64 cubed, Faithful | 790 | 679 | 619 |
| 64 cubed, Faithful, render scale 0.5 | 1 407 | 1 285 | 1 203 |
| 64 cubed, Fastest | 1 112 | 1 065 | 963 |
| 64 cubed, Fastest, render scale 0.5 | 1 613 | 1 540 | 1 480 |

These are lower than the earlier pass (128 cubed Faithful was 386 / 297 / 229) because this run shared the GPU with 25-50
percent load from other processes; the A/B above, under equal conditions, shows this pass's change: 0 to +5 percent.

![Frame rate model](docs/images/charts/frame_rate_model.png)

**Honest reading.** A thousand frames per second is reachable, but not at 128 cubed with the physically faithful settings:
that sits at 180-390 fps depending on the sim rate and on the load beside it. It takes the Fastest preset with a
half-resolution render, or a 64-cubed grid. The loop is limited by GPU work, mostly the volume render of the simulated
field (1.4-3.6 ms at 128 cubed) and then the step (about 2 ms), not by CPU submission (see "What a step costs the CPU"). The
frame model's prediction (`predicted_fps` in the CSV, now from the render of the real field) is still about 2x above the
measured loop at 128 cubed; the remaining gap is not explained yet (the render cost grows with the plume during the
loop, and sim and render share the GPU).

## Settings: trade exactness for speed, opt in

Every speed-for-exactness trade is an opt-in setting; the defaults are the faithful solver. The complete list with
ranges and measured effect is in [`nf_solver/SETTINGS.md`](nf_solver/SETTINGS.md). In short: `QualitySettings` on the fluid
config (active-region culling, f16 read copies, projection early-out, W-cycles, half-resolution solve, lagged projection,
warm-start variants, BFECC/RK3/limited cubic advection, turbulence forcing), `SimClock`/`StateBlend`/`step_blended` (sim rate
lower than render rate), `ScaledFluid` with an `Upsampler` hook (simulate coarse; trilinear by default, the neural upscaler
plugs in here), `LiquidQuality` (particles per cell 4/8/16, FLIP ratio, substeps, projection cycles), and presets.

| preset | 64 cubed | 128 cubed | settings |
|---|---|---|---|
| Fastest | 0.37 ms | 1.87 ms | 1 V-cycle, active-tile culling, f16 reads, Euler tracing |
| Fast | 0.28 ms | 1.56 ms | 1 V-cycle, Euler tracing |
| Balanced | 0.29 ms | 1.78 ms (runs 1.57-1.94) | 1 V-cycle |
| Faithful (default) | 0.44 ms | 2.09 ms | 2 V-cycles |
| Max | 0.89 ms | 2.99 ms | 3 V-cycles, W-cycle, RK3 tracing |

(Plume, re-measured on the fused build 2026-12-21 afternoon: `nf_final presets` three times, each 3 interleaved rounds, median of the
three; GPU at 2-45 % from other processes before the runs. The first pass, before the fusions, had 0.38 / 0.28 / 0.29 / 0.44 /
0.91 ms and 2.02 / 1.59 / 2.18 / 2.15 / 3.40 ms. The chart below is the third run.)

![Presets](docs/images/charts/quality_presets.png)

What the fast presets cost in accuracy: at 128 cubed on the plume, max divergence over max |D| after the run is 8.3e-3 for
Faithful, 0.56 for Balanced and 1.3 for Fastest (a single sample of a chaotic flow). The earlier run sampled 0.011 / 0.23 /
0.33; this pass changes no solver result (fingerprints), so the difference predates it and was not traced. The saving comes
from removing projection cycles.

![Divergence by preset](docs/images/charts/quality_presets_div.png)

Several options did **not** pay off on our scenes, and we say so (re-measured after the fusions, same runs as the presets): with
default thresholds active-tile culling is 14 percent *slower* on the dense plume at 128 cubed and 20 percent slower at 64 cubed (17
percent faster at 128 cubed with the speed test off and species threshold 1e-2, and 1.44x on a sparse plume in the unit benchmark),
f16 reads range from 0 to 18 percent slower, lagged projection saves about 2 percent at 128 cubed and nothing at 64 cubed, and the
Fastest preset is not the fastest (Fast and Balanced measured cheaper at both sizes). The first pass had culling 14-18 percent slower,
f16 from 7 percent faster to 26 percent slower and lagging 2-10 percent; those single runs were noisier.

![Opt-in options](docs/images/charts/quality_options.png)

## Using it

```bash
cd plugins/vendor/neural_fluids/sim
export CARGO_TARGET_DIR=D:/cargo-target/nf-sim     # one shared target directory
cargo test --workspace --release                   # needs a GPU adapter for the GPU tests

# gas scenes, beauty + debug view GIFs into out/showcase/
cargo run -p nf_showcase --release -- all --debug
# liquid hero scenes (and --classic for the original surface)
cargo run -p nf_final --release --example liquid_hero -- all
# tests' scenes as slice images
cargo run -p nf_solver --release --example dump_scenes
# final measurements and charts
bash nf_final/run_all.sh                   # every measurement group in turn, see nf_final/NOTES.md
```

A fluid, in code (this is the plume scene of `nf_solver::scenes`):

```rust
let gpu = nf_core::Gpu::new().expect("no adapter");
let mut c = FluidConfig::new([96, 160, 96], 2.0 / 96.0);          // cells, metres per cell
c.ambient_density = 1.2;
let mut smoke = Species::new("smoke", 0.9);                         // lighter than the air: it rises
smoke.extinction = 6.0; smoke.colour = [0.92, 0.92, 0.95]; smoke.dissipation = 0.05;
c.species = vec![smoke];
c.boundaries = Boundaries { open_lo: [true, false, true], open_hi: [true, true, true] };
c.emitters = vec![Emitter { shape: Shape::Sphere { center: [0.9, 0.18, 1.0], radius: 0.2 },
                            species: Some(0), fraction: 1.0, rate: 20.0, velocity: Some([0.0, 0.8, 0.0]) }];
c.colliders = vec![Collider::fixed(Shape::Sphere { center: [1.15, 1.1, 1.0], radius: 0.25 })];
c.vorticity = 0.4;
let mut fluid = FluidSystem::new(&gpu, c);
loop { fluid.step(1.0 / 60.0); /* fluid.extinction_buffer() is the renderer's volume */ }
```

Liquids use `LiquidSystem` and `LiquidConfig` the same way (species with density and viscosity, colliders, emitters, particles per
cell, FLIP ratio), see `nf_liquid/src/scenes.rs`. Rendering is `nf_render::Renderer` with a `Camera`, a `Sun` and either a volume
or a particle buffer, see `nf_render/examples/scenes.rs`.

## What is verified

All of these are tests that assert numbers (`cargo test --workspace --release`):

* **Projection:** divergence after projection for every kind (exact 1.9e-6, multigrid 4 cycles 4.7e-3, closed domain 2.1e-2 relative
  to max |D|), exact solver residual under 4.4e-6 at 32, 48 x 24 x 40 and 64 cubed, multigrid contraction on interior air
  (a regression test for a bug the liquid work found: a coarse cell with any AIR child must be AIR), GPU network parity with the CPU forward.
* **Physics:** hydrostatic rest (max speed 6.7e-8 of the natural scale with exact projection), species mass drift 7e-7 over 100 closed-box steps,
  Rayleigh-Taylor growth rate 20 percent below linear theory at 32 cells per wavelength (shrinking to 10 percent at 128; not within a few percent, and we
  say so), zero normal velocity on every collider face and divergence-free flow outside it, moving collider velocity exact, a spinning capsule's faces carry `w x r`
  and turn the medium with it, 40 colliders in one box each hold their own cells.
* **Liquid:** particle count constant and volume drift 0.17 percent over 500 sloshing steps, hydrostatic pool speed 0.0037 sqrt(gH), no
  particle inside a collider (closest 0.44 cell), two liquids of density 1:3 settle into layers, honey spreads at 0.60 of water's speed, and the dam-break
  front speed is **0.82 of the Ritter prediction** (the front is still accelerating during the measurement window; we do not claim agreement to
  better than that).
* **Renderer:** transmittance of a constant-density sphere within 0.42 percent of `exp(-sigma * chord)` (chords over 30 cells), liquid silhouette of an
  analytic ball within 0.75 px, scattering-network GPU/CPU parity 2.1e-7, no NaN or Inf over random scenes, an absorbing medium never brightens the background.
* **Determinism:** gas runs are bit-identical; liquid particle counts and positions repeat.

## Limitations and not done

* **In the engine:** the plugin's Helio pass runs `nf_solver` (a `Simulated` volume) and `nf_liquid` (a `Liquid` volume) inside its frame
  (`../feature/src/sim.rs`; the plugin's README, "Engine integration"). The engine builds `nf_core`, `nf_solver` and `nf_liquid` without
  their `standalone` feature (this workspace's default): no headless device, blocking readbacks, timers, scenes, dumps or learned projection.
  Both record each step through `nf_core::Encoder` (`encode_step`); `step` is the standalone wrapper over the same path. The nf_render
  renderer here is for this workspace's own pictures only; the engine draws with the plugin's march.
* The learned pressure projection does not beat multigrid on real states (above). The learned upscaler adds little on real coarse simulations.
* Velocity advection defaults to semi-Lagrangian (MacCormack on velocity striped); the solver is inviscid and numerically diffusive, so vortex rings smooth out after collisions, and plain plumes are laminar unless the (non-physical) turbulence forcing is on.
* Liquids: no surface tension, no air entrainment or bubbles, no ghost-fluid free-surface correction, FLIP not APIC. Thin sheets and droplets are
  blobby at 1-2.5 cm cells; shallow films show a comb pattern (unconfirmed cause: sim ripple through refraction); impacts above about 5 m/s turn to spray.
  The hero render look is far too slow for real time.
* Colliders: spheres, boxes and capsules only (a ramp is a staircase), 256 colliders by default (`max_colliders`; more are dropped, in order), 16 emitters, 4 species, 8 sub-steps.
* The multigrid checkerboard case (1:100 in 8-cell blocks) needs W-cycles; V-cycles contract at 0.685.
* GPU time is not exactly idle-GPU time (2-5 percent background load in the earlier pass, 25-50 percent in the 2026-12-21 one), and fps numbers are engine-side only (no window or present).
* The scattering network has not been compared to a reference path tracer.
* Single training seed per network; differences of a few percent between network variants are within noise.
* CPU submission is not what limits the loop (measured, "What a step costs the CPU"); the largest costs left are GPU work:
  the volume render of the simulated field, the fine-level smoothing of the projection, and the liquid's particle-to-grid
  and grid-to-particle passes (neither of the two particle-to-grid variants tried helped). Every speed figure here is from
  one RTX 4090; a GPU whose L2 does not hold a 128-cubed level may rank the fusions differently (not measured).
* GPU tests wait on the device with no timeout. Once, during the final run, `nf_render`'s test binary hung for about 15 minutes while the desktop shared the GPU; it passed in 4 s on rerun and in the full workspace run after that. Cause not found. In the 2026-12-21 runs its tests failed once each in the full workspace run (a timing assertion, then a wgpu panic in `box_transmittance_exact`) and passed 10 of 10 alone, twice; `nf_render` was not changed in that pass.
