# Plugin_NeuralFluids

> **The real-time fluid solver runs in the engine.** A `Simulated` volume is a gas on
> [`sim/`](sim/README.md)'s MAC-grid solver (buoyancy, multigrid pressure projection, colliders, emitters), a
> `Liquid` volume is its FLIP liquid; both step inside the plugin's Helio pass and feed the march's density. See
> [Engine integration](#engine-integration).

Neural Fluids for [Pulsar](https://github.com/Far-Beyond-Pulsar/Pulsar-Native):
**general-purpose fluid volumes** — boxes of density medium (fog, smoke,
simulated fluids, and toward high-fi water and mixing) whose **multiple
scattering comes from a small frozen neural network** (12 → 16 → 16 → 2,
2,096 bytes), evaluated in WGSL while the medium is marched. No ML runtime,
nothing trained or loaded from outside at run time.

The march and its multiple-scattering network come from
[`neural_fog`](../neural_fog); the simulation is the plugin's own solver
(`sim/`). What is *not* here yet is listed at the bottom
([Future work](#future-work)).

## Simulated and liquid volumes

A simulated volume is a gas on the solver's grid: lighter than the air it
rises, heavier it sinks, it is pressure-projected (incompressible), carried
around colliders and fed by its emitter. A liquid volume is the solver's FLIP
particle liquid in the same box. The feature's GPU test
(`feature/tests/simulation.rs`) runs both through the real pass and writes a
frame of each (a light and a heavy plume, a pool with and without a collider,
a dam break) to `<target>/tmp/neural_fluids/`.

| | |
|---|---|
| ![Plume](docs/images/preview_plume.png)<br>**Plume** | ![Shells](docs/images/preview_shells.png)<br>**Shells** |
| ![Nebula](docs/images/preview_nebula.png)<br>**Nebula** | ![Blocks](docs/images/preview_blocks.png)<br>**Blocks** |
| ![Clouds](docs/images/preview_clouds.png)<br>**Clouds** | ![Smoke](docs/images/preview_smoke.png)<br>**Smoke** |
| ![Sheets](docs/images/preview_sheets.png)<br>**Sheets** | ![Blobs](docs/images/preview_blobs.png)<br>**Blobs** |
| ![Cumulus](docs/images/preview_cumulus.png)<br>**Cumulus** | ![Stratus](docs/images/preview_stratus.png)<br>**Stratus** |
| ![Cirrus](docs/images/preview_cirrus.png)<br>**Cirrus** | ![Mist](docs/images/preview_mist.png)<br>**Mist** |
| ![Column](docs/images/preview_column.png)<br>**Column** | ![Ring](docs/images/preview_ring.png)<br>**Ring** |

> **About these pictures.** They are offline previews, not engine frames:
> [`readme_charts.rs`](feature/examples/readme_charts.rs) marches the shipped
> weights and preset shapes on the CPU, one 10 m box at density 1.4 over a
> made-up ground and sky. **The sky light and ground bounce on the medium are
> added by the preview only**; the plugin lights it with the sun and lamps. No
> lamps, temporal filter or upsample here.

**Contents:** [Getting started](#getting-started) ·
[Component](#the-component) · [Settings](#settings) ·
[Your own volumes](#your-own-volumes-vol) · [How it works](#how-it-works) ·
[The network](#the-network) · [Cost](#cost) · [Limits](#limits) ·
[Troubleshooting](#troubleshooting) · [Developing](#developing) ·
[Future work](#future-work)

## Getting started

The plugin lives at `plugins/vendor/neural_fluids` in a Pulsar-Native checkout:

```bash
git clone --recursive https://github.com/Far-Beyond-Pulsar/Pulsar-Native
```

It is enabled by default (id `pulsar.neural_fluids`). To turn it off for a
project, in its `Pulsar.toml`:

```toml
[plugins]
"pulsar.neural_fluids" = false
```

Then, in the level editor:

1. Add **Fluid Volume** from the environment entries.
2. Make sure the level has a **directional light** (the sun). Without one the
   medium only dims what is behind it, emits, and is lit by lamps.
3. Move, rotate and scale the object; set **size** on the component.
4. Pick a **preset** and **seed**, or point it at a [`.vol` file](#your-own-volumes-vol).

## The component

`FluidVolumeComponent`, one box of fluid.

| Property | Default | Range | What it does |
|---|---|---|---|
| `enabled` | on | | Draw this volume |
| `density` | 0.6 | 0 – 50 | Extinction per metre where the shape is densest |
| `albedo` | 0.9 grey | 0 – 1 per channel | Fraction of extinction that scatters; tints the medium |
| `emission` | black | | Light emitted per metre |
| `anisotropy` | 0.4 | −0.85 – 0.85 | Positive scatters forward (glow around the sun), negative back |
| `multiple_scattering` | 1.0 | 0 – 4 | Strength of the network's light. 1 is as trained, 0 turns it off |
| `light_intensity` | 1.0 | 0 – 20 | Multiplier on lights, for this volume |
| `density_source` | Preset | Preset, VolumeFile, Simulated, Liquid | Where the density comes from |
| `preset` | Clouds | 14 families | Which family |
| `seed` | 1 | 0 – 100000 | Which member of the family |
| `volume_asset` | empty | path | `.vol` file, relative to the project |
| `volume_index` | 0 | 0 – 255 | Which volume of the file |
| `size` | 10, 6, 10 | metres | Full box extent before the object's scale |
| `edge_fade` | 0.1 | 0 – 1 | Softens the box's sides, as a fraction of its half extent |

`density` is per metre, so a larger box at the same density looks thicker.

### The preset shapes

Middle slice through each 128³ preset (seed 1). White is empty, dark is dense.

| Plume | Shells | Nebula | Blocks |
|---|---|---|---|
| ![](docs/images/slice_plume.png) | ![](docs/images/slice_shells.png) | ![](docs/images/slice_nebula.png) | ![](docs/images/slice_blocks.png) |
| **Clouds** | **Smoke** | **Sheets** | **Blobs** |
| ![](docs/images/slice_clouds.png) | ![](docs/images/slice_smoke.png) | ![](docs/images/slice_sheets.png) | ![](docs/images/slice_blobs.png) |
| **Cumulus** | **Stratus** | **Cirrus** | **Mist** |
| ![](docs/images/slice_cumulus.png) | ![](docs/images/slice_stratus.png) | ![](docs/images/slice_cirrus.png) | ![](docs/images/slice_mist.png) |
| **Column** | **Ring** | | |
| ![](docs/images/slice_column.png) | ![](docs/images/slice_ring.png) | | |

The first eight (Plume to Blobs) are the families the network was trained on,
ported from its data generator, so they are within what it has seen. Cumulus,
Stratus, Cirrus, Mist, Column and Ring were added for scene building: **the
network was not trained on them**, so its multiple scattering is less certain
there.

### Simulated gases and liquids

`density_source = Simulated` replaces the shape with a **gas** on the fluid
solver (`sim/nf_solver`): a MAC grid over the box (its longest side has
*Simulation Resolution* cells, the others follow the box's proportions),
semi-Lagrangian / MacCormack advection, buoyancy from the gas's density against
the air (`gas_density`: below 1 rises), an optional viscosity, decay and
vorticity confinement, and a multigrid pressure projection. `Liquid` makes it
the solver's **FLIP/PIC liquid** (`sim/nf_liquid`) in the same box: particles
under gravity, incompressible, with an optional viscosity.

Authoring on the component (*Simulation*): `gas_density`, `liquid_density`,
`viscosity`, `dissipation`, `vorticity`, an emitter (`emitter_enabled`,
`emitter_position` in the box's -1..1, `emitter_radius`, `emitter_velocity`
along the box's axes, `emitter_rate` for a gas; a liquid's emitter is a stream
along its velocity), `initial_fill` (the fraction of the box's height filled at
the start) and `open_top`. Gravity follows the box's orientation.

Colliders: the physics plugin's colliders flagged as obstacles
(`fog_obstacle` on the Collider component) are walls to both: physics derives
one obstacle source row per flagged collider (`helio_neural_fog_api` owns the
layout), this plugin's row join places each at its owner's transform, and each
solver takes the 16 that reach its box, as spheres, boxes (the box around a
turned box) and capsules (cylinders and cones as the capsule around them),
moving with their owner (the wall's velocity is how far it moved). Mesh and
convex-hull colliders have no compact shape and are no walls.

## Settings

Project settings, group **Neural Fluids**.

| Setting | Default | Options |
|---|---|---|
| Neural Fluids | on | Off removes the work from the frame |
| Resolution | half | quarter, half, full |
| Steps | 64 | 32, 64, 96, 128 (as trained) |
| Network Rate | every 2nd step | every step, 2nd, 4th |
| Local Lights | on | Point and spot lights light the medium |
| Responsiveness | 0.1 | 0.03 – 0.5: lower is smoother, slower to follow changes |
| Simulation Resolution | 64 | 32, 48, 64, 96, 128: cells along the longest side of a simulated or liquid volume's grid |
| Simulation Quality | faithful | fastest, fast, balanced, faithful, max: the solver's preset (`sim/nf_solver/SETTINGS.md`); below faithful trades exactness for speed |
| Pressure Solve | the preset's | multigrid 1, 2 or 3 V-cycles, or conjugate gradient to 1e-6 (reference) |
| Simulation Rate | 60 | 30, 60, 120 fixed steps per second of the scene's clock |
| Simulation Steps Per Frame | 4 | 1 – 8: a slower frame drops the rest of its backlog |
| Simulation Sub-steps | automatic | automatic (CFL for gases, the preset's for liquids), or 1, 2, 4 |
| Simulation Interpolation | off | draw the blend of the last two states between steps (fast thin features ghost) |
| Simulation Memory | 1024 MB | 64 – 8192: what all simulated and liquid volumes may hold together |

**Debug views** (viewport): *Neural Fluids: Scatter* shows the light the medium
adds, on black; *Neural Fluids: Transmittance* shows how much of the picture
passes through (white is all).

## Your own volumes (`.vol`)

A volume of any size is accepted and resampled to 128³ with trilinear
filtering. The file is re-read when it changes on disk, and the path is packaged
with the game.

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

## How it works

```mermaid
flowchart LR
  C[FluidVolumeComponent] --> S[source row]
  S -->|row join with<br/>the object's transform| R[neural_fluids_volumes]
  C --> K[shape registry]
  K -->|made on a worker| A[density atlas<br/>up to 8 shapes]
  R --> M
  A --> M
  subgraph Pass [Neural fluids pass, media slot]
    V[resolve<br/>sun + lamps per volume] --> M[march<br/>reduced resolution]
    M --> T[temporal<br/>reproject + clamp]
    T --> X[composite<br/>colour × T + S]
  end
  L[lights and shadow maps] --> V
  L --> M
  X --> O[neural_fluids_hdr]
```

Along each camera ray, inside each box (nearest first, at most 4 per pixel):

```mermaid
flowchart TD
  P[step: read density] -->|empty| P
  P --> Q[sun: shadow map, then 4 samples<br/>of the volume's own shadow]
  Q --> N{network due?}
  N -->|yes| E[8 probes + local values<br/>→ 12 inputs → MLP → w1, w2]
  N -->|no| U[reuse last w1, w2]
  E --> Sum[add single + multiple scattering,<br/>lamps, emission; reduce transmittance]
  U --> Sum
  Sum -->|until opaque or out of the box| P
```

## The network

`12 → 16 → 16 → 2`, LeakyReLU, softplus on the outputs: 514 parameters, 480
multiply-adds. It predicts only what single scattering misses, and colour is
applied outside it:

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

### What it adds

The same scene with the medium lit **as the plugin lights it** (sun only). Left:
single scattering. Middle: with the network. Right: the network's light alone,
**brightened 4×**. Without the network the shadowed sides go nearly black.

![Blobs comparison](docs/images/compare_blobs.png)
![Clouds comparison](docs/images/compare_clouds.png)

![Network share of scattered light by preset](docs/images/network_share.svg)

Dense, solid shapes gain the most; thin wisps gain the least.

### How its outputs behave

Both charts evaluate the shipped weights on a simplified input: a uniform
medium, with the probes computed analytically. Real shapes move around these
curves.

![Network outputs against extinction](docs/images/network_extinction.svg)

![Multiple scattering against view angle](docs/images/network_angle.svg)

### Accuracy

Measured in the training repository (`neural-volumetric-renderer`), not in this
plugin: against a 256-path Monte Carlo reference on two volumes, mean
multiple-scattering 0.00182 (network) vs 0.00209 (reference), mean relative
error 0.088. That check used that renderer's marcher and lighting.

## Cost

No GPU timings have been measured for this plugin yet. What can be stated from
the code:

![Worst-case density samples per ray](docs/images/cost_samples.svg)

These are upper bounds: empty steps cost one sample, and a ray stops once it is
opaque.

| Resource | Size |
|---|---|
| Density atlas, per shape (128³ with mips) | 2.4 MB |
| Density atlas, 8 shapes | 19.2 MB |
| Weights uniform | 2,064 bytes |
| Volumes per level / per pixel | 64 / 4 |
| Lamps per volume | 4 |
| Simulated or liquid volumes | 8 (each its band of the density texture: side³ × 8 bytes) |
| A gas's solver | about 185 bytes per cell: 19.5 MB at 48³ (measured, `nf_core::Gpu::allocated_bytes`), so about 46 MB at 64³ and 370 MB at 128³; a liquid's adds its particles (32 bytes each). All of them bounded by *Simulation Memory* |

With no live volume, or before any shape is ready, the pass passes the scene
colour through without marching.

To spend less, in order: resolution `quarter`, steps `32`, network every `4th`
step, local lights off.

## Limits

- **Known bug, inherited from neural fog, not yet fixed:** in the editor, on a
  large outdoor level, enabling volumes turned the sky black and the medium did
  not appear. With the volumes disabled or the plugin off, the same view
  rendered correctly. The cause is not known. The pictures in this file are
  offline previews, not engine frames.
- One sun; no sky or ambient light on the medium.
- Lamps give single scattering only (the network was trained for one distant light).
- Volumes do not shadow each other or the scene's surfaces.
- Transparent surfaces drawn after the media slot are not composited.
- The network works in units of the box's largest side: a strongly non-cubic
  box is outside what it was trained on.
- At most 8 distinct shapes are drawn at once (a preset + seed, or a file + index).
- The plugin's icon is neural fog's until a dedicated one is drawn.

## Troubleshooting

| You see | Check |
|---|---|
| No medium | The plugin is enabled, the *Neural Fluids* setting is on, the volume is enabled, `density` > 0 |
| No medium for a moment after adding | The shape is still being made on a worker |
| No medium with a `.vol` file | The path (relative to the project) and `volume_index`; the log says `neural fluids shape: …` |
| Medium is dark | The level has a directional light; `albedo` is not near 0 |
| Some volumes missing | More than 8 distinct shapes: the log warns |
| Grain or trails when moving | Raise *Responsiveness*, or raise *Steps* |

## Developing

```bash
cargo test -p helio-pass-neural-fluids -p neural_fluids_component -p neural_fluids_plugin

# redraw every still image in docs/images (about a minute, on the CPU)
cargo run --release -p helio-pass-neural-fluids --example readme_charts

# the solver's own suites, benches and showcase (its standalone workspace)
cd sim && CARGO_TARGET_DIR=<target>/nf-sim cargo test --workspace --release
```

The engine's GPU tests load the profiler's and SceneDB's implementation
libraries: build and test with them in the selection,
`-p profiling_impl -p scenedb_impl --features scenedb_impl/gpu,scenedb_impl/telemetry`.

| Path | What |
|---|---|
| `src/` | The root plugin crate: every registration |
| `component/` | The component and its derived source row |
| `editor/` | The level editor entry |
| `feature/` | `helio-pass-neural-fluids`: rows, shapes, pass, simulations (`src/sim.rs`), shaders, weights |
| `sim/` | The fluid solver: `nf_core`, `nf_solver`, `nf_liquid` (built into the engine without `standalone`), and its standalone workspace |

Read [`AGENTS.md`](AGENTS.md) before changing anything that renders.

**Retraining the network:** in `neural-volumetric-renderer`, run
`cargo run -p train --release` and copy `assets/weights.bin` to
`feature/assets/weights.bin`. The 12 inputs and the layer sizes must not change
without changing the shader and `weights.rs` with them.

## Future work

- A dedicated `fluid_obstacle` flag and a `pulsar.neural_fluids` api crate, so
  fluids owns its obstacle contract instead of reading
  `helio_neural_fog_api`'s source rows (physics change included).
- High-fi water: a surface treatment over the liquid's particles (the water
  plugin's surface seam), and spray from the break's impacts.
- More than one authored species per volume (the solver holds four) and their
  colours in the band.
- Oriented boxes as colliders (the solver's boxes are axis-aligned in the
  volume's grid; a turned box is taken as the box around it).
- The learned projection (`ProjectionKind::Neural`) in the engine: it needs
  `nf_neural`, which the engine build leaves out.
- A dedicated plugin icon.

## Engine integration

How `sim/` runs inside the pass (`feature/src/sim.rs`):

1. **Build.** `nf_core`, `nf_solver` and `nf_liquid` are the engine's
   workspace members (they sit under the plugin's member path) and the
   feature takes them with `default-features = false`. Their `standalone`
   feature (headless device, blocking readbacks, GPU timers, scenes, dumps, the
   learned projection with `nf_neural`, `image`) is the `sim/` workspace's
   only. The engine and `sim/` both use wgpu 30; in the engine it is the
   engine's fork through its `[patch.crates-io]`. `nf_core::Gpu::from_parts`
   wraps the engine's device; one per solver, so its bytes are its own.
2. **Recording.** `FluidSystem::encode_step` and `LiquidSystem::encode_step`
   record one step into any `nf_core::Encoder`: the pass hands them the
   frame's graphics stream. `step` is the standalone wrapper (one encoder, one
   submit) over the same path. Parameters are per-dispatch slots of a paged
   arena that keeps every step of a submission (`begin_submit` once per frame)
   and uploads only the bytes that changed; bind groups are cached. A gas's
   CFL count comes from a max-velocity read that arrives without waiting
   (`nf_core::AsyncWord`), plus what the body force adds in one step.
3. **Lifetime.** One solver per simulated row (its index is its band), at most
   8, made when the row asks and its kernels are built, rebuilt when the box's
   size, the authoring or the settings change, dropped with the row. A volume
   that would pass *Simulation Memory* holds no medium (logged once). Time is a
   fixed-step accumulator over the scene's clock (paused scene: no steps), at
   most *Simulation Steps Per Frame*; *Simulation Interpolation* blends the
   last two states (`nf_solver::StateBlend`).
4. **Density.** One compute dispatch per volume and stepped frame resamples
   the solver's per-cell density (a gas's extinction relative to the volume's
   `density`, a liquid's particle density up to 1) into its band of the 3D
   density texture; the march reads that band as before. A band whose solver
   is not ready is emptied once.
5. **Compiles.** The solver's kernels and the band's pipeline compile off the
   frame (`helio_core::compile::Compiling`) when a volume first simulates; the
   liquid's when one is first a liquid. A device binding fewer than 14 storage
   buffers per stage simulates nothing (logged).

Gravity and colliders come from the rows the pass reads back without waiting
(the volume rows and the placed obstacle rows), mapped into each volume's grid
on the CPU when either changes.

## License

MPL-2.0, see [`LICENSE`](LICENSE).
