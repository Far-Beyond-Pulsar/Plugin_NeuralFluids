# Neural Fluids

Real-time **fluids** for [Pulsar](https://github.com/Far-Beyond-Pulsar/Pulsar-Native): gas and smoke simulated on a
MAC grid, and FLIP particle liquids, both stepped by GPU solvers inside the engine's frame. A Helio volume march draws
them, and its multiple scattering comes from a small frozen network (12 → 16 → 16 → 2, 2,096 bytes) evaluated in WGSL.
No ML runtime, nothing trained or loaded from outside at run time.

## Getting started

In the level editor:

1. Add **Fluid Volume** from the level editor's environment entries.
2. Make sure the level has a **directional light** (the sun). Without one the medium only dims what is behind it, emits,
   and is lit by lamps.
3. Move, rotate and scale the object; set **size** on the component.
4. Pick a **density source**: a preset and seed, a [`.vol` file](#your-own-volumes-vol), a simulated gas, or a liquid.

## What you need

- [Pulsar-Native](https://github.com/Far-Beyond-Pulsar/Pulsar-Native). The plugin comes with its source (`plugins/vendor/neural_fluids`), so there is nothing else to download. It is on by default. To turn it off for a project, add `"pulsar.neural_fluids" = false` under `[plugins]` in the project's `Pulsar.toml`.
- A graphics card that allows at least 14 storage buffers per shader stage, for simulated gas and liquid.
- A directional light in the level (the lights plugin). Without lights the medium only dims and glows.

Every image below is a real simulation rendered by this plugin's solver workspace ([`sim/`](sim/README.md)), 480x270
loops on an RTX 4090. Gas scenes run on 96-128 cubed grids with the Faithful preset; liquids are GPU FLIP with 1.5-4.5
million particles.

## Contents

[Getting started](#getting-started) · [The component](#the-component) · [Settings](#settings) ·
[Your own volumes](#your-own-volumes-vol) · [How it works](#how-it-works) · [The scattering network](#the-scattering-network) ·
[Performance](#performance) · [Limits](#limits) · [Troubleshooting](#troubleshooting) · [Developing](#developing) ·
[Future work](#future-work) · [Engine integration](#engine-integration) · [License](#license)

The solver's deep dive (design, every chart, verified numbers, limitations) is in [`sim/README.md`](sim/README.md).

## Gas

| | |
|---|---|
| ![plume](sim/docs/images/anim/plume_sphere.gif)<br>**Smoke plume flowing around a sphere** | ![rt](sim/docs/images/anim/rayleigh_taylor.gif)<br>**Two-fluid Rayleigh-Taylor mixing (slow motion, orbiting camera)** |
| ![pour](sim/docs/images/anim/gas_pour.gif)<br>**Heavy gas pouring down steps and through pillars** | ![pillars](sim/docs/images/anim/pillar_wind.gif)<br>**Wind through a grid of pillars** |
| ![hot](sim/docs/images/anim/hot_plume_box.gif)<br>**Hot buoyant plume rolling up past a box** | ![rings](sim/docs/images/anim/vortex_rings.gif)<br>**Two vortex rings colliding** |
| ![wake](sim/docs/images/anim/sphere_wake.gif)<br>**A sphere dragged through smoke (moving collider)** | |

## Liquid

| | |
|---|---|
| ![waterfall](sim/docs/images/anim/hero_waterfall_rocks.gif)<br>**Waterfall over rocks into a pool (3.5 M particles)** | ![splash](sim/docs/images/anim/hero_ball_splash.gif)<br>**Ball dropped into a pool: crown and rebound jet (4.5 M)** |
| ![dam](sim/docs/images/anim/hero_dam_pillars_ramp.gif)<br>**Dam break through a pillar field and up a ramp (1.5 M)** | ![grate](sim/docs/images/anim/hero_grate_pour.gif)<br>**Water poured through a grating (2.0 M)** |
| ![slosh](sim/docs/images/anim/hero_slosh_tank.gif)<br>**Sloshing tank with obstacles (4.5 M)** | ![wave](sim/docs/images/anim/hero_wave_column.gif)<br>**A wave wrapping two columns (1.9 M)** |
| ![layers](sim/docs/images/anim/hero_layers.gif)<br>**Honey, water and oil, stirred by a falling ball (4.4 M)** | |

## Debug views

Every scene can also render a panel view straight from the solver state: the lit render beside speed, vorticity,
pressure, divergence and density slices.

![Rayleigh-Taylor debug view](sim/docs/images/anim/rayleigh_taylor_debug.gif)

| | |
|---|---|
| ![](sim/docs/images/anim/hero_waterfall_rocks_debug.gif) | ![](sim/docs/images/anim/hero_ball_splash_debug.gif) |
| ![](sim/docs/images/anim/plume_sphere_debug.gif) | ![](sim/docs/images/anim/hot_plume_box_debug.gif) |
| ![](sim/docs/images/anim/gas_pour_debug.gif) | ![](sim/docs/images/anim/pillar_wind_debug.gif) |
| ![](sim/docs/images/anim/vortex_rings_debug.gif) | ![](sim/docs/images/anim/sphere_wake_debug.gif) |

## Performance at a glance

RTX 4090, release build, GPU timestamps for stage times, pipelined submits for frame rates. Full method and data:
[sim/README.md](sim/README.md#performance).

| ![fps](sim/docs/images/charts/step_fps_vs_grid.png) | ![loop](sim/docs/images/charts/frame_rate_model.png) |
|---|---|
| Simulation step rate against grid size, by pressure solver | Whole loop (simulate + render) at 30, 60 and 120 Hz simulation |
| ![stages](sim/docs/images/charts/stage_breakdown.png) | ![render](sim/docs/images/charts/render_cost.png) |
| Where a step's time goes at 128 cubed | Volume render cost |

## The component

`FluidVolumeComponent`, one box of fluid.

| Property | Default | Range | What it does |
|---|---|---|---|
| `enabled` | on | | Draw this volume |
| `density` | 0.6 | 0 – 50 | Extinction per metre where the fluid is densest |
| `albedo` | 0.9 grey | 0 – 1 per channel | Fraction of extinction that scatters; tints the medium |
| `emission` | black | | Light emitted per metre |
| `anisotropy` | 0.4 | −0.85 – 0.85 | Positive scatters forward (glow around the sun), negative back |
| `multiple_scattering` | 1.0 | 0 – 4 | Strength of the network's light. 1 is as trained, 0 turns it off |
| `light_intensity` | 1.0 | 0 – 20 | Multiplier on lights, for this volume |
| `density_source` | Preset | Preset, VolumeFile, Simulated, Liquid | Where the density comes from |
| `preset` | Clouds | 14 families | Which family (Preset source) |
| `seed` | 1 | 0 – 100000 | Which member of the family |
| `volume_asset` | empty | path | `.vol` file, relative to the project (VolumeFile source) |
| `volume_index` | 0 | 0 – 255 | Which volume of the file |
| `size` | 10, 6, 10 | metres | Full box extent before the object's scale |
| `edge_fade` | 0.1 | 0 – 1 | Softens the box's sides, as a fraction of its half extent |

`density` is per metre, so a larger box at the same density looks thicker.

### Density sources

- **Preset**: a procedural density shape (14 families). The first eight (Plume to Blobs) are the families the scattering
  network was trained on; Cumulus, Stratus, Cirrus, Mist, Column and Ring were added for scene building and the network
  was not trained on them, so its multiple scattering is less certain there.
- **VolumeFile**: a `.vol` file ([format](#your-own-volumes-vol)).
- **Simulated**: a **gas** on the solver's MAC grid over the box (its longest side has *Simulation Resolution* cells, the
  others follow the box's proportions): semi-Lagrangian / MacCormack advection, buoyancy from the gas's density against
  the air (`gas_density`: below 1 rises, above sinks), optional viscosity, decay and vorticity confinement, and a
  multigrid pressure projection.
- **Liquid**: the solver's **FLIP/PIC liquid** in the same box: particles under gravity, incompressible, with an optional
  viscosity.

### Simulation properties

Category *Simulation*, used by the Simulated and Liquid sources:

| Property | Range | What it does |
|---|---|---|
| `gas_density` | 0.05 – 4 | A gas's density against the air (1): below rises, above sinks |
| `liquid_density` | 100 – 3000 | A liquid's density |
| `viscosity` | 0 – 1 | Viscosity |
| `dissipation` | 0 – 5 | Decay of the density |
| `vorticity` | 0 – 5 | Vorticity confinement (0: off, the physical default) |
| `initial_fill` | 0 – 1 | The fraction of the box's height filled at the start |
| `open_top` | | Whether the box's top is open |

Gravity follows the box's orientation.

### Emitter

`emitter_enabled`, `emitter_position` (in the box's −1..1), `emitter_radius` (0.01 – 20), `emitter_velocity` along the
box's axes, and `emitter_rate` (0 – 100, for a gas). A liquid's emitter is a stream along its velocity.

### Colliders

The physics plugin's colliders with **Affects Fluids** on (the Collider component's Effects) are walls to both solvers:
they reach this plugin through the frame's collision sources (see "Collision sources" below); this plugin's row join
places each at its owner's transform, and each solver takes the ones that reach its box (up to 256), as spheres, boxes
(turned boxes stay turned) and capsules (a cylinder or cone is the capsule inside it). They carry their body's linear and
angular velocity, so a spinning collider drags the medium round. Mesh and convex-hull colliders have no compact shape and
are no walls.

### Collision sources

Colliders reach fluids through one kind-agnostic contract, `helio_frame_api::collision` (the frame owns it; see
`.agents/COLLISION_SOURCES.md` in Pulsar-Native). A producer (physics) writes one 80-byte `CollisionSourceRow` per
collider under `collision_sources`: an effects mask, layer bits, a shape kind (box, sphere, capsule, cylinder, cone), its
axis, its centre offset in the owner's space, its dimensions, and the body's linear and angular velocity while it moves.
This plugin builds `collision::table(.., effects::FLUIDS, MAX_OBSTACLES)` in its row join: the frame's placement places
the rows flagged for fluids (or for every effect) at their owners into `PlacedCollider` rows (`neural_fluids_obstacles`),
up to 1024 of them. Without a producer the source buffer is absent and nothing is placed.

From there everything stays on the GPU; no collider row is read back:

1. **Gather** (`feature/shaders/neural_fluids_colliders.wgsl`, one workgroup per volume): each placed row is mapped into
   the volume's grid (its own axes, metres from its low corner), dropped when it does not reach the grid, and written in
   row order into the solver's collider table with both velocities. It includes the frame's snippet for the rows and the
   solver's (`nf_solver::kernels::COLLIDER_WGSL`) for the records: one definition of each.
2. **Tile mask** (`coll_mask.wgsl`): per 8^3 cells, one bit per collider that reaches them. The gather sizes this dispatch,
   so a volume no collider reaches runs none.
3. The solvers' kernels (solid cells, wall faces, particles) test only the colliders of their tile. A wall face takes the
   normal component of `linear + angular x (face - centre)`.

Both run on a frame that steps, and only when the placed rows or the volume rows have a new version (or the solver is new).
The placed rows get a new version whenever any object's transform changes, so in a scene where unrelated objects move the
gather runs too; it then rewrites the same table. A moving or spinning body changes its own transform, which is what keeps
the gather running while a collider moves, with no velocity read on the CPU.

**Capacity.** A volume holds 256 colliders (`sim::SIM_COLLIDERS`), scene-wide 1024 are placed (`MAX_OBSTACLES`). Past either,
the first rows win, in row order: the choice does not depend on timing or on the camera, but a row past the limit is no wall
even when it is nearer. 256 records are 32 KB per volume, plus at most 32 bytes of mask per 8^3 cells (128 KB at 128 cubed);
the kernels' cost follows the colliders near each tile, not the capacity.

**Cost**, against the CPU mapping this replaced (128 cubed gas, static spheres of 4 cells radius, RTX 4090 shared with other
work at 92-99 % utilisation; old and new interleaved over 160 rounds, order alternating, medians):

| colliders | GPU: gather + mask | GPU: cells + faces, old | GPU: cells + faces, new | CPU: record a step, old | CPU: new, rows changed | CPU: new, unchanged |
|---|---|---|---|---|---|---|
| 1 | 0.013 + 0.011 ms | 0.323 ms | 0.305 ms | 87 us | 57 us | 44 us |
| 16 | 0.013 + 0.016 ms | 0.317 ms | 0.304 ms | 92 us | 54 us | 45 us |
| 64 | 0.013 + 0.022 ms | 0.307 ms (16 act) | 0.330 ms | 88 us | 53 us | 45 us |
| 256 | 0.015 + 0.029 ms | 0.331 ms (16 act, 10th percentile) | 0.317 ms | 94 us | 53 us | 44 us |

- On the GPU the new path is **not cheaper**: a frame whose rows changed costs 0.02-0.04 ms more than the old one, which did
  that work on the CPU. A frame whose rows did not change costs the same as before within the noise. What it buys is every
  collider acting instead of the first 16, their real velocities, and walls that are not frames late.
- On the CPU it saves about 35 us per volume on a frame whose rows changed. The old path's row readback (a copy and a
  map) is not in its number.
- The gather was timed as its own dispatch in a bench, not inside a full editor frame.

**A moving volume.** A collider's velocity is its body's, in the world. When the volume itself moves past a collider that
stands still, the solver sees the wall's new place but not a wall velocity.

## Settings

Project settings, group **Neural Fluids**.

| Setting | Default | Options |
|---|---|---|
| Neural Fluids | on | Off removes the work from the frame |
| Resolution | half | quarter, half, full: the march's resolution against the frame's |
| Steps | 64 | 32, 64, 96, 128 (as trained): samples along each ray |
| Network Rate | every 2nd step | every step, 2nd, 4th |
| Local Lights | on | Point and spot lights light the medium (single scattering only) |
| Responsiveness | 0.1 | 0.03 – 0.5: lower is smoother, slower to follow changes |
| Simulation Resolution | 64 | 32, 48, 64, 96, 128: cells along the longest side of a simulated or liquid volume's grid |
| Simulation Quality | faithful | fastest, fast, balanced, faithful, max: the solver's preset ([`sim/nf_solver/SETTINGS.md`](sim/nf_solver/SETTINGS.md)); below faithful trades exactness for speed |
| Pressure Solve | the preset's | multigrid 1, 2 or 3 V-cycles, or conjugate gradient to 1e-6 (reference, slow) |
| Simulation Rate | 60 | 30, 60, 120 fixed steps per second of the scene's clock |
| Simulation Steps Per Frame | 4 | 1 – 8: a slower frame drops the rest of its backlog |
| Simulation Sub-steps | automatic | automatic (CFL for gases, the preset's for liquids), or 1, 2, 4 |
| Simulation Interpolation | off | draw the blend of the last two states between steps (fast thin features ghost) |
| Simulation Memory (MB) | 1024 | 64 – 8192: video memory all simulated and liquid volumes may hold together; a volume that would exceed it holds no medium |

**Debug views** (viewport): *Neural Fluids: Scatter* shows the light the fluid adds, on black; *Neural Fluids:
Transmittance* shows how much of the picture passes through (white is all).

## Your own volumes (`.vol`)

A volume of any size is accepted and resampled to 128³ with trilinear filtering. The file is re-read when it changes on
disk, and the path is packaged with the game.

`neural-volumetric-renderer` writes the format:

```bash
cargo run -p data-gen --release -- gen-assets --out-dir assets
```

To write it yourself (`NVVOL001`, little-endian):

| Part | Bytes | Fields |
|---|---|---|
| Header | 32 | magic `NVVOL001`, `u32` version = 1, `u32` count (1 – 256), 16 unused |
| Directory, one per volume | 64 | name (32, zero-padded), `u32` dx, dy, dz, `u64` offset, `u64` size, 4 unused |
| Data | dx·dy·dz each | one byte per voxel (0 empty, 255 densest), x fastest, then y, then z |

## Performance

Numbers from [sim/README.md](sim/README.md#performance): RTX 4090, release build, GPU timestamps for stage times,
pipelined submits for frame rates (engine-side cost only, no window or present).

> Step times were measured with 25-50% background GPU load from other processes, so they read a little high; the
> before/after comparison of the 2026-12-21 fusions in [sim/README.md](sim/README.md#performance) is interleaved and
> is the cleaner number (128 cubed step 2.38 -> 1.91 ms GPU).

| Measurement | Result |
|---|---|
| Simulation step, 128 cubed, multigrid 2 × V(2,2) (default) | 2.50 ms, 386 fps (1.91 ms GPU in the A/B) |
| Simulation step, 64 cubed, multigrid 2 × V(2,2) | 0.532 ms, 1,734 fps |
| Volume render, plume, 128 cubed, 960x540, network on | 0.65 ms |
| Volume render, dense smoke ball, 128 cubed, 960x540 | 1.48 ms |
| FLIP sub-step, Faithful, 0.28 M / 1.1 M / 2.2 M / 3.8 M particles | 0.73 / 1.9 / 3.3 / 5.3 ms |
| Whole loop, 128 cubed Faithful (sim 30 / 60 / 120 Hz) | 326 / 248 / 184 fps |
| Whole loop, 128 cubed Fastest, render scale 0.5 | 1,108 / 1,119 / 964 fps |
| Whole loop, 64 cubed Faithful | 790 / 679 / 619 fps |

**Honest reading.** A thousand frames per second is reachable, but not at 128 cubed with the physically faithful
settings: the full loop there sits at roughly 180-330 fps. It takes the Fastest preset, a half-resolution render, or a
64-cubed grid. The loop waits on the GPU, mostly on the volume render of the simulated field, not on CPU submission
(recording a step costs 17-110 microseconds); fusing dispatches made the gas step 11-20% faster at 128 cubed and left the
liquid about where it was (P2G and G2P are its biggest costs).

| ![fps](sim/docs/images/charts/fps_vs_grid.png) | ![presets](sim/docs/images/charts/quality_presets.png) |
|---|---|
| Frame rate against grid size | Quality presets: step cost |
| ![liquid](sim/docs/images/charts/liquid_substep.png) | ![mg](sim/docs/images/charts/mg_convergence.png) |
| Liquid sub-step cost against particle count | Multigrid convergence per cycle |

Memory:

| Resource | Size |
|---|---|
| Density atlas, per shape (128³ with mips) | 2.4 MB |
| Density atlas, 8 shapes | 19.2 MB |
| Weights uniform | 2,064 bytes |
| Volumes per level / per pixel | 64 / 4 |
| Lamps per volume | 4 |
| Simulated or liquid volumes | 8 (each its band of the density texture: side³ × 8 bytes) |
| A gas's solver | about 185 bytes per cell: 19.5 MB at 48³ (measured, `nf_core::Gpu::allocated_bytes`), so about 46 MB at 64³ and 370 MB at 128³; a liquid's adds its particles (32 bytes each). All bounded by *Simulation Memory* |

With no live volume, or before any shape is ready, the pass passes the scene colour through without marching.

To spend less, in order: march resolution `quarter`, steps `32`, network every `4th` step, local lights off, a lower
*Simulation Quality* preset or *Simulation Resolution*.

## Limits

- **Known bug, not yet fixed:** in the editor, on a large outdoor level, enabling volumes turned the sky black and the
  medium did not appear. With the volumes disabled or the plugin off, the same view rendered correctly. The cause is not
  known.
- One sun. The light from all sides (the sky's, and with GI the scene's bounce: Helio's `air_light`) counts as even: its
  mean over all directions, scattered as often as it is in the volume (Helio's `media_lit_evenly`), so smoke is no
  brighter on the side of the brighter sky.
- Lamps give single scattering only (the network was trained for one distant light).
- Volumes shadow each other and the scene from the sun alone, not from lamps, and the ground only in a level with an
  atmosphere. Two volumes on one line of sunlight count as one spread between them for what stands in the gap.
- Where the frame is ray traced there are no shadow maps: the meshes' shadows in a volume are
  rays, at 8 places along each camera ray a light (the maps: every step), smoothed over frames.
- A pixel's smoke has one distance. Glass inside it takes the smoke before it as if the smoke were even.
- The network works in units of the box's largest side: a strongly non-cubic box is outside what it was trained on.
- At most 8 distinct preset or file shapes are drawn at once, and at most 8 simulated or liquid volumes.
- Liquids: no surface tension, no air entrainment or bubbles, FLIP not APIC; thin sheets and droplets are blobby at
  1-2.5 cm cells. The solver's full list is in [`sim/README.md`](sim/README.md#limitations-and-not-done).
- Colliders: spheres, boxes and capsules only, 256 per volume and 1024 in the scene (first rows win). A volume that moves
  past a resting collider gets no wall velocity from it.

## Troubleshooting

| You see | Check |
|---|---|
| No medium | The plugin is enabled, the *Neural Fluids* setting is on, the volume is enabled, `density` > 0 |
| No medium for a moment after adding | The shape is still being made on a worker, or the solver's kernels are compiling |
| No medium with a `.vol` file | The path (relative to the project) and `volume_index`; the log says `neural fluids shape: …` |
| A simulated volume stays empty | *Simulation Memory* may be too small for it (the log says so once); the device must allow at least 14 storage buffers per stage |
| Medium is dark | The level has a directional light; `albedo` is not near 0 |
| Some volumes missing | More than 8 distinct shapes or simulated volumes: the log warns |
| Grain or trails when moving | Raise *Responsiveness*, or raise *Steps* |

## For developers

Pulsar-Native vendors this repository as a git submodule at `plugins/vendor/neural_fluids`. It builds only inside a Pulsar-Native checkout:

```bash
git clone --recursive https://github.com/Far-Beyond-Pulsar/Pulsar-Native
```

### Read this honestly: the neural parts

The simulation core is a classic, carefully optimised grid solver (multigrid pressure projection). We built and
trained the learned components, measured them against that core on real solver states, and report what happened:

| learned component | verdict (measured) |
|---|---|
| **Learned pressure projection** (3D U-Net + smoothing sweeps), [details](sim/nf_neural/RESULTS.md) | **Does not beat multigrid** on real states at equal GPU time. It beats 16 plain red-black Gauss-Seidel sweeps, and wins only on synthetic 1000:1 density-contrast cases. Shipped as an opt-in mode, **not** the default. |
| **Learned detail upscaler** (coarse sim to 2x/4x finer density), [details](sim/nf_upres/RESULTS.md) | Helps a little: the round-2 2x net is 12.5 percent lower L1 than cubic interpolation on held-out nudged pairs (almost all from sharp wind-pillar scenes; 1-5 percent on smoke, worse on Rayleigh-Taylor). It does not recover turbulence the coarse sim never had. Not loaded by default: the solver's `Upsampler` hook defaults to trilinear and the engine does not build the upscaler. |
| **Learned multiple-scattering network** (12-16-16-2 MLP, in the volume renderer) | Used as is, as a generated shader function (Helio's `helio-network-fit`, whose tests hold what the GPU gives to the CPU's); on/off switch measured (15-35 percent of render time). Against a path tracer of the same volumes, smoke in the sun is typically 10 percent off, at worst 28 (`feature/tests/multiple_scattering.rs`). |

The default configuration is therefore the fast, accurate classical path. In the engine, the learned projection is not
built in at all (see [Future work](#future-work)).

### How it works

Solver → density band → march. The frame's media composite puts the result among the fog, the clouds
and what draws after them.

```mermaid
flowchart LR
  C[FluidVolumeComponent] --> S[source row]
  S -->|row join with<br/>the object's transform| R[neural_fluids_volumes]
  C --> K[shape registry]
  K -->|made on a worker| A[density atlas<br/>up to 8 shapes]
  S --> G[gas / liquid solver<br/>stepped in the frame]
  G -->|one resample dispatch| B[density band]
  R --> M
  A --> M
  B --> M
  R --> W
  A --> W
  B --> W
  subgraph Early [Density pass, before the lighting]
    W[each volume drawn into<br/>the frame's map of the sun]
  end
  W -->|shadow on ground, glass, fog,<br/>and the other volumes| F[whatever the sun lights]
  subgraph Pass [Neural fluids pass, media slot]
    V[resolve<br/>sun + lamps per volume] --> M[march<br/>reduced resolution]
    M --> T[temporal<br/>reproject + clamp]
  end
  L[lights, and shadow maps<br/>or the meshes' rays] --> V
  A[the atmosphere: the colour<br/>it leaves of the sun] --> M
  I[the light the air holds:<br/>sky and bounce] --> M
  L --> M
  T -->|light, opacity,<br/>mean distance| O[Helio's media composite]
```

Along each camera ray, inside each box (nearest first, at most 4 per pixel):

```mermaid
flowchart TD
  P[step: read density] -->|empty| P
  P --> Q[sun: shadow map or ray, the clouds and<br/>other volumes, then 4 samples<br/>of the volume's own shadow]
  Q --> N{network due?}
  N -->|yes| E[8 probes + local values<br/>→ 12 inputs → MLP → w1, w2]
  N -->|no| U[reuse last w1, w2]
  E --> Sum[add single + multiple scattering,<br/>lamps, the surroundings' light,<br/>emission; reduce transmittance]
  U --> Sum
  Sum -->|until opaque or out of the box| P
```

### The scattering network

`12 → 16 → 16 → 2`, LeakyReLU, softplus on the outputs: 514 parameters, 480 multiply-adds. It predicts only what single
scattering misses, and colour is applied outside it:

```
multiple = (w1 · albedo + w2 · albedo²) · sun_radiance
```

| Inputs | Meaning |
|---|---|
| 1 – 4 | Transmittance toward the sun at 0.05, 0.2, 0.8, 2.4 box sides |
| 5 – 6 | Ambient occlusion on two shells around the point |
| 7 | Local density |
| 8 | Albedo luminance |
| 9 | Extinction per box side |
| 10 | Anisotropy |
| 11 | Cosine between the sun and view directions |
| 12 | Near-field optical step |

Accuracy, measured in the training repository (`neural-volumetric-renderer`), not in this plugin: against a 256-path
Monte Carlo reference on two volumes, mean multiple-scattering 0.00182 (network) vs 0.00209 (reference), mean relative
error 0.088. That check used that renderer's marcher and lighting. In this plugin,
`feature/tests/multiple_scattering.rs` traces the light through three presets with the sun behind and ahead: typically
10 percent off, at worst 28 (dense, white, backlit smoke, too bright). Input 11 is 1 with the sun straight ahead, as
in the phase function: until this test both marches gave the network its opposite, and smoke that scatters forward was
up to twice too bright with the sun behind the camera and too dark against it. Turning the network off saves 15-35
percent of render time (measured in `sim/`).

### Developing

```bash
cargo test -p helio-pass-neural-fluids -p neural_fluids_component -p neural_fluids_plugin

# the solver's own suites, benches and showcase (its standalone workspace)
cd sim && CARGO_TARGET_DIR=<target>/nf-sim cargo test --workspace --release
```

The engine's GPU tests load the profiler's and SceneDB's implementation libraries: build and test with them in the
selection, `-p profiling_impl -p scenedb_impl --features scenedb_impl/gpu,scenedb_impl/telemetry`.

| Path | What |
|---|---|
| `src/` | The root plugin crate: every registration |
| `component/` | The component and its derived source row |
| `editor/` | The level editor entry |
| `feature/` | `helio-pass-neural-fluids`: rows, shapes, pass, simulations (`src/sim.rs`), shaders, the scattering network |
| `sim/` | The fluid solver: `nf_core`, `nf_solver`, `nf_liquid` (built into the engine without `standalone`), and its standalone workspace; the gallery above is generated there |

Read [`AGENTS.md`](AGENTS.md) before changing anything that renders.

**The scattering network** is `feature/shaders/neural_fluids_scattering.wgsl`, a function with its 514 numbers in it, in
the form every small network of the engine has (Helio's `helio-network-fit`). It is trained in
`neural-volumetric-renderer` (`cargo run -p train --release`); put the layers it writes into a
`helio_network_fit::Network` and save what its `wgsl` gives over that file. What the network is asked is the march's
`encode_inputs`: a change there needs another training.

### Future work

- High-fi water: a surface treatment over the liquid's particles (the water plugin's surface seam), and spray from the
  break's impacts.
- More than one authored species per volume (the solver holds four) and their colours in the band.
- The volume's own velocity in the walls' (a box carried past resting colliders).
- The learned projection (`ProjectionKind::Neural`) in the engine: it needs `nf_neural`, which the engine build leaves out.
- A faster liquid transfer (sorted-particle P2G); the liquid is the slowest part of the loop at 4.5 M particles.
- A dedicated plugin icon.

### Engine integration

How `sim/` runs inside the pass (`feature/src/sim.rs`):

1. **Build.** `nf_core`, `nf_solver` and `nf_liquid` are the engine's workspace members (they sit under the plugin's
   member path) and the feature takes them with `default-features = false`. Their `standalone` feature (headless device,
   blocking readbacks, GPU timers, scenes, dumps, the learned projection with `nf_neural`, `image`) is the `sim/`
   workspace's only. The engine and `sim/` both use wgpu 30; in the engine it is the engine's fork through its
   `[patch.crates-io]`. `nf_core::Gpu::from_parts` wraps the engine's device; one per solver, so its bytes are its own.
2. **Recording.** `FluidSystem::encode_step` and `LiquidSystem::encode_step` record one step into any
   `nf_core::Encoder`: the pass hands them the frame's graphics stream. `step` is the standalone wrapper (one encoder,
   one submit) over the same path. Parameters are per-dispatch slots of a paged arena that keeps every step of a
   submission (`begin_submit` once per frame) and uploads only the bytes that changed; bind groups are cached. A gas's
   CFL count comes from a max-velocity read that arrives without waiting (`nf_core::AsyncWord`), plus what the body force
   adds in one step.
3. **Lifetime.** One solver per simulated row (its index is its band), at most 8, made when the row asks and its kernels
   are built, rebuilt when the box's size, the authoring or the settings change, dropped with the row. A volume that
   would pass *Simulation Memory* holds no medium (logged once). Time is a fixed-step accumulator over the scene's clock
   (paused scene: no steps), at most *Simulation Steps Per Frame*; *Simulation Interpolation* blends the last two states
   (`nf_solver::StateBlend`).
4. **Density.** One compute dispatch per volume and stepped frame resamples the solver's per-cell density (a gas's
   extinction relative to the volume's `density`, a liquid's particle density up to 1) into its band of the 3D density
   texture; the march reads that band as before. A band whose solver is not ready is emptied once.
5. **Compiles.** The solver's kernels and the band's pipeline compile off the frame (`helio_core::compile::Compiling`)
   when a volume first simulates; the liquid's when one is first a liquid. A device binding fewer than 14 storage
   buffers per stage simulates nothing (logged).

6. **Colliders.** Gathered on the GPU from the frame's placed colliders into each solver's table ("Collision sources"
   above).

The pass still reads one buffer back, without waiting: its volume rows. The CPU decides from them which solvers exist, what
they are built from (the box's size, the authoring) and which shapes to load, and maps gravity into each grid's axes.

## License

MPL-2.0, see [`LICENSE`](LICENSE).
