# Plugin_NeuralFluids

Neural Fluids for [Pulsar](https://github.com/Far-Beyond-Pulsar/Pulsar-Native):
**general-purpose fluid volumes** — boxes of density medium (fog, smoke,
simulated fluids, and toward high-fi water and mixing) whose **multiple
scattering comes from a small frozen neural network** (12 → 16 → 16 → 2,
2,096 bytes), evaluated in WGSL while the medium is marched. No ML runtime,
nothing trained or loaded from outside at run time.

The first iteration ships the rendering and simulation pipeline of
[`neural_fog`](../neural_fog) under a fluids identity: the same marching
multiple-scattering network, the same semi-Lagrangian density simulation with
wind, curl-noise turbulence and collider obstacles. What is *not* here yet is
listed at the bottom ([Future work](#future-work)).

## Simulation situations

The plugin's kinds of medium, each a GIF looping the medium's motion: fog
sloshing under a low sun, a campfire plume rising on a travelling wave, two
fluids mixing where their boxes overlap, and a liquid released as a break
against a collider, settling into a pool.

| | |
|---|---|
| ![Fog](docs/images/sim_fog.gif)<br>**Fog sloshing at dawn** | ![Smoke](docs/images/sim_smoke.gif)<br>**A plume rising** |
| ![Mixing](docs/images/sim_mixing.gif)<br>**Two fluids mixing** | ![Liquid](docs/images/sim_liquid.gif)<br>**A break settling into a pool** |
| ![Colliders](docs/images/sim_obstacles.gif)<br>**Fog around colliders** | |

> **About these GIFs.** Like the stills below, they are a CPU mirror of the
> march shader, not engine frames: the shipped weights and preset shapes, over
> rows whose density warps on a periodic sine, so each GIF loops. The liquid
> one is different: its density comes from the plugin's own particle solver
> (`liquid_demo.rs` below) running on the device, read back and marched on the
> CPU. The engine's own simulation advects a GPU grid with wind, curl noise and
> collider obstacles; these motions stand in for it.
> [`sim_gifs.rs`](feature/examples/sim_gifs.rs) redraws the preset ones.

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

### Simulated fluids and hard walls

`density_source = Simulated` replaces the shape with a **simulation**: a density
grid per volume that every frame advects along the wind plus curl-noise
turbulence, refills at its windward edge, dissipates, and is **displaced around
colliders flagged `fog_obstacle`** on the physics plugin's Collider component —
a voxel inside a collider's shape holds no density, so the medium flows around
the wall and piles against its windward side. The wall follows the body: move
or rotate the object (or let a rigid body carry it) and the fluid parts around
it.

The cross-plugin seam is the engine's, and it is neural fog's today: physics
derives one obstacle source row per flagged collider (`helio_neural_fog_api`
owns the layout), this plugin's row join places each at its owner's transform
on the GPU, and the simulation reads the placed rows — change-driven, nothing
scans per frame. Mesh and convex-hull colliders have no compact shape yet and
displace nothing. A dedicated `fluid_obstacle` flag with this plugin's own api
is future work; until then fluids and neural fog share the same source rows.

For a demo: add a Fluid Volume with **Simulated**, then a few objects with
**Collider → fog_obstacle** on (a rigid body between them if you want it to
move), and set the wind in the settings below.

### Liquids

`density_source = Liquid` turns the box into a **liquid**: particles under
gravity that push each other apart (position-based fluids, Macklin & Müller),
fall, splash and settle into a surface the march draws. Colliders flagged
`fog_obstacle` are hard walls the liquid splashes against; the box's walls and
floor hold it, its top stays open so a volume can be filled. The solver runs
on the device (`liquid.rs`: one band per volume, a bounded neighbour grid, two
constraint passes, XSPH viscosity), and the density it splats into is exactly
what the march reads — a liquid volume lights and scatters like every other
medium. What is not here yet: a surface treatment (the water plugin's seam)
and spray; see [Future work](#future-work).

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
| Simulation Resolution | 64 | 32, 64, 128: voxels along one side of a simulated volume's grid |
| Simulation Wind Speed | 1.0 | 0 – 10 m/s the medium is carried at |
| Simulation Wind Direction | 0° | around the world's up axis (0: along +X) |
| Simulation Turbulence | 0.8 | 0 – 4 m/s of curl-noise swirl |
| Simulation Dissipation | 0.05 | 0 – 1 per second the medium fades in place |
| Liquid Radius | 0.35 | 0.1 – 1.5 m: the distance over which liquid particles push apart |
| Liquid Viscosity | 0.1 | 0 – 1: 0 water-like, 1 honey-like |
| Liquid Particles | 65536 | 1024 – 262144 per liquid volume: the splat's resolution and the solver's cost |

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

# redraw the simulation-situation GIFs in docs/images (tens of minutes, on the CPU)
cargo run --release -p helio-pass-neural-fluids --example sim_gifs

# redraw the liquid GIF: the particle solver runs on the device, its density
# is read back and marched (a few minutes)
cargo run --release -p helio-pass-neural-fluids --example liquid_demo
```

| Path | What |
|---|---|
| `src/` | The root plugin crate: every registration |
| `component/` | The component and its derived source row |
| `editor/` | The level editor entry |
| `feature/` | `helio-pass-neural-fluids`: rows, shapes, pass, shaders, weights |

Read [`AGENTS.md`](AGENTS.md) before changing anything that renders.

**Retraining the network:** in `neural-volumetric-renderer`, run
`cargo run -p train --release` and copy `assets/weights.bin` to
`feature/assets/weights.bin`. The 12 inputs and the layer sizes must not change
without changing the shader and `weights.rs` with them.

## Future work

- A dedicated `fluid_obstacle` flag and a `pulsar.neural_fluids` api crate, so
  fluids owns its obstacle contract instead of reading
  `helio_neural_fog_api`'s source rows (physics change included).
- High-fi water: a surface treatment over the liquid solver's density (the
  water plugin's surface seam), and spray from the break's impacts.
- Mixing between densities and kinds, and multi-species volumes.
- A dedicated plugin icon.

## License

MPL-2.0, see [`LICENSE`](LICENSE).
