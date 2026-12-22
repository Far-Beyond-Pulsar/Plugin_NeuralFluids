# nf_solver notes

GPU MAC-grid solver for generic gases, smoke and heavy/light mixtures (up to 4 species). Contract: `../DESIGN.md`.
Everything below is from a test or a measurement on this machine (RTX 4090, wgpu 30 / Vulkan, release build);
timings are provisional because other agents use the GPU at the same time and no timestamp queries exist in
`nf_core::Gpu` (see "Timing method").

## Layout

| file | what |
|---|---|
| `src/kernels.rs` | kernel registry (`Pipes`, one explicit bind-group layout per kernel: uniform with dynamic offset + N storage buffers), `Params` (64 bytes), per-module parameter arena + bind-group cache (`Ctx`), pass recorder (`Rec`) |
| `src/mac.rs` | `MacBuffers`, labels `AIR/FLUID/SOLID`, face counts |
| `src/projection.rs` | `Projection`, `ProjectionKind`, `NeuralPass` slot, `cpu_stats`, `dump_case` |
| `src/domain.rs` | `Shape`, `Collider`, `Emitter`, `Species`, `Boundaries` |
| `src/colliders.rs` | `ColliderTable`: the collider records on the GPU (`set_colliders` or a host's GPU writes), kinematic motion, the 8^3 tile mask |
| `src/fluid.rs` | `FluidConfig`, `FluidSystem` (advection, forces, colliders, step, readbacks, timing) |
| `src/scenes.rs` | `smoke_plume`, `hot_plume`, `rayleigh_taylor`, `gas_pour`, `vortex_ring`, `pillars`, `all()` |
| `src/imgdump.rs` | slice PNGs (species colour, speed ramp, solids grey) |
| `shaders/*.wgsl` | the kernels listed below and their shared snippets (52 files) |
| `tests/projection.rs`, `tests/fluid.rs` | 19 asserting tests |
| `examples/dump_scenes.rs`, `examples/bench.rs` | images in `../out/nf_solver/<scene>.png`, benchmark |

## Kernels

Projection: `divergence` (D, wall velocities included, masks q; also resets the max-speed word), `rbgs` (one
colour, half-lattice dispatch so no lane idles), `jacobi` (damped, ping-pong), `residual`, `apply_dot` (A p
fused with the p.Ap partial sums), `resid_restrict` (fine residual fused with restriction, also zeroes the
coarse q), `prolong` (+ correction add), `coarsen` (dispatch k: coefficients of level k and labels of level
k + 1, both read only the labels of level k), `coarse_solve` (one workgroup, q in shared memory, each thread's
stencil read once into registers, 32-64 RB sweeps inside one dispatch), `grad` (all three components in one
dispatch, optional velocity clamp, and the max |velocity| of the values it writes: workgroup reduce + one
atomicMax), `sum_reduce`, `dot2`, `scalar` (single-workgroup finish of the partial sums + all PCG scalar logic
on the GPU), `sub_mean`, `cg_update`, `cg_pupdate`, `fill`, `copy`.
Solver: `advect_vel` (per component at its own staggered position, RK2 trace, SL or MacCormack pass 2 with
min/max limiter), `advect_scalar` (all 4 species as one vec4), `sum4`/`scalar4`/
`rescale` (species mass fix), `maxvel` (only for a lagged step whose projection did not run), `cell_update`
(collider rasterisation to labels through the tile mask, emitters, dissipation, density / viscosity / extinction per cell), `faces`
(beta, wall velocities with the collider's spin, buoyancy, emitter velocity, all three axes in one dispatch), `vorticity` (cell-centred
velocity from the faces, curl and |curl|), `confine`, `viscosity` (one Jacobi iteration of the implicit
diffusion per axis). Colliders: `coll_advance` (kinematic colliders move on the GPU, so each step of a submission has its
own pose), `coll_mask` (one bit per collider and 8^3 tile, an indirect dispatch: none without colliders); both only when
the records changed. The record is `shaders/colliders.wgsl` (8 vec4; record 0 the header), the queries
`shaders/collider_query.wgsl`; `nf_liquid` and the engine's gather include the same files.

Every step is ONE command encoder and one submit, no readback in the hot path (the CFL max-velocity read is
the only readback, and only when `substeps = None`). Parameters of all dispatches of a module are written once
per encode into a dynamic-offset uniform arena (one `write_buffer`), bind groups are cached by buffer identity.

## Per-step pass (dispatch) count

Open domain, defaults (velocity SL, species MacCormack), no confinement / viscosity, 1 sub-step:
advection 5 per sub-step (+2 per step and +3 per sub-step for the species mass fix, closed domains only),
cells+faces 2, projection: Jacobi(20) 22, RBGS(20) 42, MG 1xV(2,2) 37 (64^3) / 48 (128^3), MG 2xV(2,2) 68 / 89,
MG 4xV(2,2) 130 / 171, Exact about 1240 / 1550 (fixed 30 PCG iterations, device-side done flag turns them into
no-ops after convergence). Vorticity confinement +2, viscosity +3 per iteration + 3 copies. The plume scene (with
confinement) records 77 dispatches per step at 64^3 and 98 at 128^3 (82 and 104 before the fusions of
2026-12-21, below).

### Dispatch fusions (2026-12-21) and what was measured

Each keeps the result bit for bit (checked with `nf_final fingerprint` / `fpcmp` against the previous build on 13
cases: every projection kind, W-cycle with the early-out gate, half-resolution solve, culled + f16 advection,
RK3, MacCormack / BFECC, a closed singular box, two liquids):

| change | dispatches per plume step | measured (RTX 4090) |
|---|---|---|
| `grad` reduces the max velocity (no `fill` + `maxvel`) | -2 | |
| `vorticity` computes the cell-centred velocity itself (no `centervel`, no 16 B/cell `vc` buffer) | -1 | forces 0.30 -> 0.18 ms at 128^3 |
| `coarsen`: one dispatch per level pair | -3 (128^3) / -2 (64^3) | |
| `coarse_solve` reads each thread's stencil once (was: labels, coefficients and the cell index on every one of its 64 half sweeps) | 0 | projection 0.445 -> 0.338 ms (64^3), 1.16 -> 1.09 ms (128^3) |

Tried and removed (no gain, measured):
* `advect_vel` for the three components in one dispatch (one thread per grid node): -2 dispatches per sub-step and
  bit-identical (with the axis as a runtime loop; three calls with constant axes differed in the last bits, up to 1e-6
  relative after 40 steps), but the advection stage got slower: 0.42 -> 0.49 ms at 128^3 in 3 of 3 interleaved rounds.
* the bottom of the V-cycle (the 16^3 level and the coarsest) in ONE workgroup: -20 dispatches per step, but one
  SM doing 4096 cells is latency bound: +0.16 ms per step at 64^3 (pipelined 0.60 -> 0.76 ms).
* a red-black sweep PAIR in one dispatch (8^3 tile, the first colour recomputed on a one-cell ring in shared
  memory): -16 dispatches per cycle, but 1.8x slower per sweep pair at 128^3 (0.051 -> 0.09 ms): the level stays in
  the 4090's 72 MB L2, so the second pass costs little and the ring recomputation more. It may pay on a GPU whose L2
  does not hold the level (not measured).
* binned P2G in the liquid (shared-memory accumulation per 128 particles when their footprint fits 360 cells; integer
  sums, so exact) and spreading a cell's particles over different lanes: P2G unchanged within noise (4.4-4.8 ms at
  4.5 M particles either way).

## Conventions that differ from or refine DESIGN.md (contract issues)

1. **Gradient sign.** With `D = sum sign*u` and `A q = D` (positive operator) the divergence-free update is
   `u' = u + beta (q_hi - q_lo)` (so `q = -dt/dx p`). DESIGN.md writes `u' = u - beta (q_hi - q_lo)`, which gives
   `div u' = 2 D`. `A q = D` (what the trainer sees) is unchanged. Verified by every divergence test.
2. **`encode` returns `Result<(), ProjectionError>`** (needed for `Neural` without a network). Extra public
   entry points `encode_divergence / encode_solve / encode_gradient` (tests, dumps). One `encode*` call per queue
   submit per `Projection` (the parameter arena is reset by each call).
3. `Neural{polish_sweeps}` is a documented variant: `Projection::set_neural_pass(Some(Box<dyn NeuralPass>))`
   installs a pass that runs after the divergence kernel (and mean subtraction) and before the polish RBGS
   sweeps; without one `encode` returns `NeuralUnavailable`. Tested with a stub that proves the call order.
4. Singular domains: `MacBuffers::singular` must be set by the caller (the FluidSystem sets it to "no open
   side"); the solver then subtracts the mean of D, of z in PCG, and of q. A liquid with AIR cells must set
   `singular = false`.
5. Face coefficient between two FLUID cells = `rho_ref / (0.5 (rho_a + rho_b))` (arithmetic mean of the density,
   i.e. beta of the mean density, not the mean of beta); fluid-air faces use the fluid side; a border face is
   a wall unless that side is open, then it takes the inside cell's beta and the outside is q = 0.
6. Gravity acts as `g (1 - beta)` per face (pressure deviation from the ambient hydrostatic pressure): open
   lateral boundaries stay quiet, a uniform ambient gas feels no force. With `rho_ref = ambient density`.
7. `ProjectionStats::max_div_after` is only meaningful after the step was submitted (CPU, blocking).

## Multigrid

Coarsening 2x2x2 (ceil on odd dims) until every dim <= 8; coarse label FLUID if any child is FLUID, else AIR if
any is AIR, else SOLID; coarse beta = mean of the covered fine faces, 0 next to a coarse SOLID cell
(re-discretisation); restriction = 0.5 * block sum of the fine residual (4 x average: coarse operator is the fine
one with h doubled), prolongation = cell-centred trilinear (3/4, 1/4) renormalised over non-SOLID coarse cells,
AIR / open-border neighbours count as value 0; smoother red-black Gauss-Seidel, pre red-black, post black-red.
`coarse_damp` (default 0.9) scales the prolongated correction; see measured effect below.

## Measured results (tests, `cargo test -p nf_solver --release -- --nocapture`)

Projection (tests/projection.rs):
* Divergence after one projection, 32^3, 1:100-ish density layers plus a solid ball, `max|div after| / max|D|`:
  Exact 1.9e-6 (open top) / 3.1e-6 (closed) [tolerance asserted 2e-4]; 4 x V(2,2) 4.7e-3 / 2.1e-2 [5e-2];
  RBGS 200 sweeps 1.2e-3 / 1.6e-3 [1e-2]; Jacobi 200 sweeps 2.7e-3 / 7.6e-3 [5e-2].
* Exact: `max|Aq - D| / max|D|` between 4e-7 and 4.4e-6 on 32^3, 48x24x40 and 64^3, open and closed [asserted
  < 1e-5]; L2 residual 1.6e-7 .. 1.0e-6 of |D|. (f32 floor: CG cannot go below ~1e-5 relative L2 in the
  hydrostatic case; it is stable there because z is mean-subtracted in singular domains, without that the
  constant mode drifted and the residual grew with iterations.)
* Multigrid asymptotic convergence factor per V(2,2) (geometric mean of the residual-L2 ratio over the cycles
  before the f32 floor), plain cycle (`coarse_damp = 1`), 64^3, open top: **constant coefficient 0.165** [< 0.3],
  **1:100 layered interface 0.183** [< 0.5], closed singular constant 0.119, **1:100 checkerboard of 8-cell
  blocks 0.685** (hard case, not asserted; the piecewise-averaged coarse operator with trilinear prolongation is
  not made for jumps at every few cells; use it as the CG preconditioner or add more cycles there).
* RBGS vs Jacobi at 40 sweeps (density 1:10, open top): residual / |D| 1.76e-3 vs 3.69e-3 (asserted < 0.7 x).
* Robustness (measured, asserted): in the plume scene (64^3, sphere obstacle, open sides, emitter), one warm-started
  V(2,2) per step with `coarse_damp = 1` raised the worst-cell `max|div|/max|D|` to **4.4** (over-correction next
  to the obstacle / open boundary); with 0.9 it is **0.028**. At 128^3 the same: 6.2 vs 0.061. Two V(2,2) per
  step: 2.2e-3 (undamped) vs 4.2e-3 (damped) at 64^3. V(1,1) cycles are only safe damped. The cause is not
  investigated further (a proper operator-dependent prolongation near solids would be the real fix).
* Dump: `dump_case` writes `NFPC` v1 (size asserted); `FluidSystem::step_capturing(dt, path, with_ref)` writes the
  case of a real step with `q_prev` = warm start and `q_ref` from an Exact solve (not exercised by a test beyond
  the writer).

Fluid (tests/fluid.rs):
* Hydrostatic rest (16x32x16 closed box, heavy species rho 3 in the bottom half over ambient 1, g = 9.81, 50 steps
  of 0.01 s): `max|u|` 3.0e-7 m/s with Exact (ratio to sqrt(gH) = 6.7e-8), 1.3e-5 with 2 x V(2,2) (2.8e-6)
  [asserted < 1e-3]; the species fraction does not move (0 / 4.4e-4).
* Species mass, closed 32^3 box, swirl flow of 1.5 m/s, 100 steps of 0.02 s, MacCormack + limiter: with the mass
  fix **7e-7** relative drift [asserted < 1e-3]. WITHOUT the fix: MacCormack + limiter drifts **+53 %**, plain
  semi-Lagrangian **-8.8 %** (neither scheme is conservative; the stirring compresses filaments below the cell
  size). Semi-Lagrangian WITH the fix still drifts 1.2e-3 because the rescale is clamped at fraction 1 (the fix
  is only exact where the field has head room). The fix (`conserve_mass`, default on) rescales each species after
  every advection sub-step and is only active when every domain side is closed. Values stay in [0, 1] (asserted).
* Rayleigh-Taylor, quasi-2D box 1 x 2 x 0.125 m (32x64x4), rho 3 over 1 (Atwood 0.5), g = 9.81, single mode
  cos(2 pi x / W), amplitude 0.01 m, closed box, inviscid, dt 0.005. Method: the column integral of the heavy
  fraction gives the interface height h(x); the amplitude a(t) is its projection on cos(k x); for zero initial
  velocity `a(t) = a0 cosh(sigma t)`, so `sigma_meas = acosh(a/a0) / t` at t = 0.5 s (a/a0 = 4.7, linear regime).
  Theory `sqrt(A g k)` = 5.551 /s. Measured **4.461 /s (-19.6 %)** with Exact and with 2 x V(2,2) (asserted within
  25 %). The deficit is numerical interface smearing and decreases with resolution (one-off run, MacCormack
  velocity: 32 cells per wavelength -19 %, 64: -11 %, 128: -10 %; semi-Lagrangian at 64: -6.5 %): it is NOT within
  a few percent, only within the stated 25 %.
* Flow past a sphere (48x32x32, x open, closed elsewhere, uniform u = 1 start, Exact): 912 solid cells, max
  |velocity| on every face of a solid cell = 0 exactly, `max|div|` outside 2.6e-7 (max|D| 0.46), flow accelerates
  to 1.37 around the sphere. Moving sphere (0.5 m/s): all 1020 solid x-faces carry exactly 0.5 (free slip,
  collider velocity), `max|div|` 1.5e-7.
* Determinism: two 25-step plume runs (vorticity confinement + viscosity iterations, MG) bit-identical in
  species, u, v, w, finite, sub-step counts equal.
* All six scenes run 40 steps finite, fractions in [0, 1], and move.

## Timing method and provisional numbers

`FluidSystem::time_stages` / `examples/bench.rs`: each stage is encoded and submitted 20 times back to back, then
the device is synced; the table is the median over 5 such measurements of the mean. This is wall clock including
submit overhead (no timestamp queries are available through `nf_core::Gpu`), so stages below ~0.1 ms are
dominated by launch / submission cost. `smoke_plume` state after 40 steps, 1 sub-step, no confinement; the
GPU was shared with other agents, **numbers are provisional**; the final benchmark has to run alone.

Measured with the default `coarse_damp = 0.9`; `div\|D\|` = `max|div after| / max|D|` at the last of 40 steps
(a single sample, it fluctuates from step to step).

| 64^3 | project ms | advect | cells+faces | max-vel | whole step ms | div/\|D\| after 40 steps |
|---|---|---|---|---|---|---|
| Jacobi 20 | 0.16 | 0.10 | 0.07 | 0.09 | 0.55 | 4.1e-2 |
| RBGS 20 | 0.26 | 0.10 | 0.07 | 0.10 | 0.67 | 2.4e-2 |
| MG 1xV(2,2) | 0.29 | 0.09 | 0.08 | 0.07 | 0.59 | 2.5e-2 |
| MG 2xV(2,2) | 0.57 | 0.09 | 0.08 | 0.15 | 0.96 | 4.2e-3 |
| MG 2xV(1,1) | 0.46 | 0.14 | 0.14 | 0.11 | 0.87 | 2.0e-2 |
| MG 3xV(1,1) | 0.65 | 0.09 | 0.10 | 0.08 | 0.93 | 7.1e-3 |
| MG 4xV(2,2) | 0.96 | 0.12 | 0.07 | 0.11 | 1.35 | 1.9e-4 |
| Exact (PCG) | 10.4 | 0.10 | 0.10 | 0.10 | 10.8 | 2.0e-6 |

| 128^3 | project ms | advect | cells+faces | max-vel | whole step ms | div/\|D\| after 40 steps |
|---|---|---|---|---|---|---|
| Jacobi 20 | 1.09 | 0.50 | 0.45 | 0.31 | 2.38 | 1.1e-1 |
| RBGS 20 | 1.49 | 0.52 | 0.47 | 0.15 | 2.74 | 8.7e-2 |
| MG 1xV(2,2) | 0.90 | 0.55 | 0.43 | 0.08 | 2.11 | 6.1e-2 |
| MG 2xV(2,2) | 1.48 | 0.51 | 0.48 | 0.10 | 2.72 | 1.1e-2 |
| MG 2xV(1,1) | 1.18 | 0.50 | 0.43 | 0.10 | 2.42 | 6.3e-2 |
| MG 3xV(1,1) | 1.64 | 0.52 | 0.45 | 0.22 | 3.04 | 1.8 (spike: V(1,1) is not reliable) |
| MG 4xV(2,2) | 2.65 | 0.57 | 0.44 | 0.24 | 3.96 | 5.6e-4 |
| Exact (PCG) | 26.7 | 0.50 | 0.44 | 0.17 | 27.8 | 5.0e-6 |

Forces stage with vorticity confinement + 8 viscosity iterations: 0.17 ms (64^3), 1.2 ms (128^3).


Against the DESIGN budget (step <= 4 ms, projection <= 1 ms at 128^3): the whole step is 2.7 ms with
2 x V(2,2) but the projection is 1.45 ms, over its 1 ms; a single V(2,2) fits (0.90 ms) and, damped, leaves
~3e-2 (64^3) to 6e-2 (128^3) of max|D| as worst-cell divergence in the plume scene. The projection is bound by memory traffic of the fine
level (8 sweeps + residual + prolongation per cycle) and 46 dispatches per cycle; not tuned further (no
multi-sweep shared-memory tiling, no V(1,1) usable undamped).

## Scenes (images in `sim/out/nf_solver/*.png`, looked at)

Each PNG: rows = 4 times; columns = species slice, speed slice (+ a second slice for the 3D scenes).
`smoke_plume` (hot light smoke from a floor emitter, sphere above it), `hot_plume` (gas 0.25 x ambient density),
`rayleigh_taylor` (48x96x48, five seeded modes, closed box), `gas_pour` (heavy gas ledge -> box and stepped ramp,
open top), `vortex_ring` (Hill's spherical vortex, smoke filled, leaves a tail), `pillars` (3x3 offset pillars,
wind 2 m/s with smoke stripes). Problems found by looking and fixed: all emitter scenes were NaN or frozen (a
parameter arena shared by two stages in one submit), the velocity MacCormack made vertical grid-scale stripes
and a spurious sheet below the sphere in the plume, so the **default velocity scheme is semi-Lagrangian**
(species stay MacCormack); the pillar slice missed the smoke stripes.

## Not done / limitations

* The `Neural` kernel now exists (`src/neural.rs`, results in `NEURAL_RESULTS.md`; multigrid is more accurate per ms on real states). GPU timestamps: `nf_core::GpuTimer`. No asynchronous CFL read (a blocking read of
  the previous step's max velocity, or fixed `substeps`).
* The hot plume is a laminar needle (no turbulence injection / noise); RT at grid-scale is noisy after the
  linear stage (inviscid, MacCormack); the checkerboard-1:100 multigrid factor (0.69) is poor; the undamped
  V-cycle over-corrects near obstacles (damped by default, cause not analysed).
* Semi-Lagrangian + MacCormack are not conservative (53 % / 9 % drift in the stirring test); only the global
  mass fix (closed domains only) hides it; open domains and emitters are not corrected.
* Viscosity uses Neumann-like handling next to walls and is explicit-wall (not a full no-slip solver); vorticity
  confinement ignores solids in the vorticity stencil; species inside solid cells are zeroed (backtraces that
  sample a collider read 0).
* AIR cells (free surface) are supported by every projection kernel and tested only through the open-boundary
  path (outside = AIR); no test with interior AIR labels (the liquid crate will exercise it).
* 1D dispatches are limited to 65535 workgroups (<= 16.7 M cells); coarsest level must be <= 512 cells (true by
  construction).
* The 2026-12-21 performance pass loaded the `helio-architecture` skill (the solver is built into the plugin's Helio pass): see "Dispatch fusions" above.
