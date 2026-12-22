# nf_showcase

Gas / smoke / mixing showcase: every frame comes from the real GPU solver (`nf_solver`, Faithful preset: multigrid 2xV(2,2),
semi-Lagrangian velocity, MacCormack species) rendered by `nf_render` (volume march with the learned scattering network,
network on, `ms_interval` 2, 12 self-shadow probes), headless, no screen capture.

```
CARGO_TARGET_DIR=D:/cargo-target/nf-sim cargo run -p nf_showcase --release -- all --debug   # from sim/
  <scene>... | all      scene names (see below)
  --debug               also write the 2x3 debug-view GIF + three debug PNG stills
  --quick               640x360, 1 spp (iteration)       --spp N   samples at 1280x720 (default 2)
  --frames N --warm N   override the recording length / warm-up steps     --res N  grid resolution (default 128)
  --out DIR             default sim/out/showcase
cargo run -p nf_showcase --release -- sheet <scene>       4x3 contact sheet of the frame PNGs (used for reviewing)
cargo run -p nf_showcase --release -- gifframe <gif> <n> <png>   decode a GIF frame (palette check)
NF_NONET=1 / NF_STEP=0.35 environment switches: network off / march step in cells (debugging only)
```

Output per scene in `sim/out/showcase/<scene>/`: `<scene>.gif` (640x360, looping, 25 fps playback, rendered at 1280x720 with
2 spp and box-downscaled = 8 samples per final pixel), `frame_0000.png ...` (the same frames, 640x360), `<scene>_debug.gif`,
`debug_0000/mid/last.png` (1760x970 stills of the debug view), `sheet.png` (review contact sheet).
`sim/out/` is gitignored scratch.

## Scenes (`src/scenes.rs`)

| name | grid (cells) | what | dt, steps/frame |
|---|---|---|---|
| `plume_sphere` | 96x160x96 (2 m wide) | light smoke from a floor emitter hits a sphere, billows around it; mild turbulence forcing (strength 5), confinement 0.6 | 0.02 s, 2 (real time) |
| `hot_plume_box` | 96x160x96 | hot gas (0.5 x ambient density) rises beside a box standing on the floor, head rolls up; turbulence forcing 16 (mild), confinement 1.5 | 0.02, 2 |
| `rayleigh_taylor` | 128^3 (1 m) | 3D, two species (heavy dark blue rho 3 over light orange rho 1), random low modes + noise on the interface, closed box, orbiting camera | 0.005, 3 (0.375x slow motion) |
| `gas_pour` | 128x80x96 (3.2 m) | dense gas (3.5 x ambient) in a tank, gate drops at step 6, pours down a five-step ramp onto the floor and around five cylinders; open top and +x | 0.02, 2 |
| `pillar_wind` | 128x48x96 (4 m) | 1.6 m/s inflow (velocity emitter), open x and top, seven smoke curtains, 3x4 staggered cylinders; 220 warm-up steps | 0.02, 2 |
| `vortex_rings` | 128x96x96 | two thin-core rings (regularised Biot-Savart, circulation 1.5, R 0.28, 2.5 % azimuthal wobble) with smoke in the cores, head-on, open, no gravity | 0.01, 2 (0.5x) |
| `sphere_wake` | 128x64x96 (3.2 m) | kinematic sphere (1.3 m/s) swept through a noisy smoke layer and back, no gravity, open sides | 0.02, 2 |

All colliders are the solver's analytic shapes drawn by the renderer from the same description (the moving sphere is read
back from `cfg.colliders` every frame). Cylinders are vertical capsules.

## Debug view (`src/debug.rs`, `src/fields.rs`, `src/colormap.rs`)

2x3 panels, 1760x970: lit volume (same camera), density slice (inferno; smoke fraction, or mixture density for RT), speed
(viridis), vorticity magnitude (magma), pressure q = -dt/dx p (dark-centred diverging map, symmetric range), |div u| per
fluid cell on a log scale 1e-3..1e1 1/s. Slices are the mid-plane (x-y for most, x-z plan view for `pillar_wind`), bilinear
over non-solid cells, solids drawn grey with an outline. Every panel has a title with units and a colour bar with ticks;
ranges are smoothed (99.5th percentile, EMA) so bars do not jump; density ranges are fixed. Footer: grid, solver, dt,
substeps, wall-clock step ms, render ms, max|u|, max|div|, time, frame. Text and bars go through `nf_report`
(`Svg` + resvg, Segoe UI); pixels are CPU-drawn. Divergence is computed from the solver's face velocities after the step, so it
is the honest residual of the 2xV(2,2) projection (a 2-cell checker pattern of about 1e-2..1e-1 1/s is visible: that is real).

## Iteration log (what looked wrong, what changed)

1. First plume render: smoke invisible. Cause: bright sky and ground haze behind white smoke. Fix: dark studio-like sky
   (zenith 0.05/0.08/0.16, horizon 0.2/0.24/0.32), haze 0.003, mid-grey checker floor. Smoke and its ground shadow now read well.
2. Emitter scenes needed a first look at the solver before anything else: `scenes::*` in `nf_solver` were not used; new
   configs live in this crate (different sizes, colours, camera-friendly layouts).
3. Camera handedness: looking along +z puts +x on the left. Gas pour, pillar wind and sphere wake flow towards +x, so their
   cameras sit on the +z side (flow left to right).
4. Plume stems too thin / slow: smoke density 0.75 -> 0.5 of ambient, emitter velocity 1.0, dissipation 0.25 (0.45 faded the
   head before the sphere). Taller domain (160 cells = 3.3 m) so the plume does not hit a flat clipped top within the loop.
5. Hot plume: a steady column with a flat top is not "rolling up". Now recorded from a cold start (warm-up 0) so the starting
   vortex head rises past the box; heavier turbulence (16) and wider emitter (0.25 m) against the laminar needle; box moved
   onto the floor.
6. Rayleigh-Taylor: mixing was complete by half the loop at 5 steps/frame. 3 steps/frame, camera pulled back (fov 0.62,
   2.7 m), exposure 1.25. The soft left/right cube silhouette is physical (optical depth ramps with chord length at a cube edge),
   not a leak (checked with network off: same).
7. Gas pour: pillars were full height and in front of the camera (right-handed view); now 0.95 m tall, gas extinction x2.4,
   camera on +z with a 3/4 view.
8. Pillar wind: first tries (pulsed slabs, 10 curtains + turbulence) became a white fog block. Now 7 thin low curtains
   (0.64 m tall), no turbulence, dark floor, high 3/4 camera, cylinder radius 0.19 (0.13 is 4 cells: octagonal in the slices).
9. Vortex rings: perspective edge-on showed bars, not rings (camera yawed 43-69 degrees from the side view). Ring collision
   expands past the domain after ~1.5 s (square clip at the boundary): loop shortened to 72 frames. Perturbation reduced from
   5 % mode 6 (visible hexagon) to 2.5 % mode 7.
10. Sphere wake: an opaque white slab hid the sphere (extinction 4/m x 2.4 m); then too thin at 0.5. Now 1.6 scale, edge fade
   of the initial layer (no box silhouette), clumpier noise, higher camera, dark floor.
11. GIF palette: NeuQuant per frame + triangular dither noise (+-1.2 levels) before quantisation for both GIFs; the first
   debug GIF had stepped colour bars and contouring in the pressure panel (256-colour limit) before dither was switched on.
   The PNG stills of the debug view have no such banding.

No change was needed in `nf_render` (shader or Rust): the volume march, shadows on ground/colliders and the network term
looked right once the backdrop was dark. `cargo test -p nf_render --release`: 10 passed (unchanged crate).

## Measured (RTX 4090, release; GPU shared with other agents, wall clock incl. the CFL readback; provisional)

See the table at the end of the last run in `sim/out/showcase_run2.log` and the report; sim ms/step is the mean over the
recorded frames (step + sync, no readbacks for the debug view), render ms/frame the GPU-synced beauty render at 1280x720, 2 spp.

## Weak points (honest)

* Smoke is soft: the solver is inviscid with numerically diffusive advection, so after collisions (vortex rings) the structure
  smooths into a clean bloom without secondary instabilities; plumes need turbulence forcing to avoid laminar needles
  (forcing is not physical turbulence).
* `pillar_wind` and `sphere_wake` read less well in the lit volume than in their slices (curtains are viewed as blinds, the
  wake is hidden by the dense layer); the debug view shows the physics much better.
* Ramp is a five-step staircase (built when the solver took only axis-aligned boxes and 16 colliders; it now takes turned boxes and 256).
* Closed-box RT renders as a translucent cube; ground checker is busy next to white smoke.
* GIF sizes: 6-11 MB beauty, 11-25 MB debug (256-colour palette per frame, no frame differencing): too large for a README as-is.
* Hot plume still reaches the top of the frame near the end; vortex rings stop before the interesting late instabilities
  because the open domain clips the expanding ring.

## Timing table (appendix; replaces the vague "Measured" paragraph above)

Mean wall-clock sim ms/step over the recorded frames (step + sync, debug readbacks excluded; includes the per-step CFL
readback) and GPU-synced beauty render ms/frame (1280x720, 2 spp). Two full runs; the GPU was shared with other agents
and busier during run 2, so run 1 is nearer the floor and both are provisional.

| scene | run 1 sim | run 1 render | run 2 sim | run 2 render |
|---|---|---|---|---|
| plume_sphere (1.47 M cells) | 7.68 | 7.7 | 27.80 | 10.3 |
| hot_plume_box (1.47 M) | 7.36 | 6.0 | 11.51 | 5.4 |
| rayleigh_taylor (2.10 M) | 6.48 | 10.1 | 11.71 | 9.6 |
| gas_pour (0.98 M) | 2.84 | 18.8 | 5.32 | 21.4 |
| pillar_wind (0.59 M) | 3.72 | 29.6 | 3.95 | 27.3 |
| vortex_rings (1.18 M) | 2.76 | 8.1 | 12.16 | 24.3 |
| sphere_wake (0.79 M) | 3.25 | 16.8 | 8.56 | 35.5 |
