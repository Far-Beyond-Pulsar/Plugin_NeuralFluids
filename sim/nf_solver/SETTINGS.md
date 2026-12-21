# nf_solver quality and performance settings

Rule: every trade of physical exactness for speed is **opt-in**. `QualitySettings::default()` is the physically
faithful behaviour the original tests cover (all of them pass unchanged). Settings live in
`src/quality.rs` (each with a doc comment on its accuracy cost), are applied with `FluidSystem::set_quality`
(`FluidConfig.quality` at construction), and the liquid ones in `nf_liquid/src/quality.rs`.

Measurements: RTX 4090, release, `substeps = Some(1)`, dt 0.02, GPU timestamps (`step_timed`). The GPU was shared
with other work for much of the session (39-99 % utilisation from other processes); numbers below are from runs
with the GPU at 3-19 % at the start, **min over 5 alternating rounds of the median of 100 steps**. Medians
include residual noise, so `ms_min` is the more reliable figure. Tests: `nf_solver/tests/quality.rs` (16),
`nf_liquid/tests/quality.rs` (2). Benchmark: `cargo run -p nf_solver --release --example bench_settings`
-> `sim/out/bench/settings.csv`.

## Settings

| setting | default | range | what it trades | measured |
|---|---|---|---|---|
| `cull: Option<CullSettings>` | `None` | `Some(..)` | skips advection/cell-update/face kernels on inactive 8^3 tiles (indirect dispatch over a compacted tile list). Divergence, forces, smoothing and the projection are NOT culled | 128^3 sparse plume: advect+cells 0.73 -> 0.25 ms (2.9x, incl. tile marking), whole step 1.95 -> 1.35 ms (1.44x), 21 % of tiles active, species L1 error 1.3e-2. 64^3: no gain (launch bound). With all tiles active: bit-identical to the full step. 96^3 plume, eps 1e-6/1e-2, dilation 2: 80 % of tiles, max diff 2e-6 (test asserts < 1e-5) |
| `cull.species_eps` | 1e-4 | >= 0 | tile is active when its species fraction exceeds it; larger = more skipped, smoke edges clipped | |
| `cull.speed_eps` | 2e-2 | >= 0 (1e9 = ignore speed) | tile active when speed exceeds it; the open plume's far-field potential flow exceeds 1e-2 everywhere, so speed alone keeps ~all tiles | 96^3: 1e-2 -> 1383/1728 tiles, 3e-2 -> 1134, 1e-1 -> 862 (dvel 6.6e-5) |
| `cull.dilation_tiles` | 1 | 0..n | dilation by the advection reach; too small = clipped advection | |
| `cull.margin` | 0 | >= 0 | extra metres around colliders/emitters | |
| `f16.velocity`, `f16.species` | false | bool | advection reads packed f16 copies (`pack2x16float`); master fields stay f32. Relative rounding 2^-11 per sample | 32^3 swirl, 100 steps: mass drift 2e-7 (f32) -> 7e-7 / 1.1e-6 / 1.6e-6, species L1 vs f32 5.8e-5 (velocity), 7.8e-4 (species), divergence unchanged (8.8e-4). Speed: no gain measured at 128^3 (read-copy pass costs what the smaller reads save). f16 master storage and f16 multigrid coarse levels are NOT implemented |
| `projection.early_out: Option<f32>` | `None` | residual/\|D\| tolerance | cycles after convergence become no-ops on the GPU (no readback; indirect args zeroed) | tolerance ~0 is bit-identical to ungated; 0.1 stops at 3.6e-2 of a 6-cycle budget (test); 128^3 plume 3e-2: ~12 % faster, same divergence (7.9e-3); dispatch bookkeeping makes it a loss on 2-cycle budgets |
| `projection.cycle` | `V` | `V`, `W{levels}` | W-cycle visits coarse levels twice: ~15 % cost, repairs the checkerboard case | 64^3 convergence factor: constant V 0.165 / W 0.109; layered 1:100 V 0.183 / W 0.153 (<= 0.2); checkerboard 1:100 8-cell blocks V 0.685 / W1 0.262 / **W2 0.150**. 2xW22 div/\|D\| 2.4e-3 vs 3.7e-3 |
| `projection.half_res` | `None` | `HalfRes{vcycles,post}` | solve at half resolution, prolong, post-smooth | 64^3: div/\|D\| 5.3e-2 with 54 dispatches vs 3.7e-3 with 70; dominated by 1xV22 at 128^3 (0.67 ms but div 1.6 / 0.8 ms div 0.10) |
| `projection.warm_start` | `Previous` | `Previous, Zero, Scaled(f), Extrapolated(t)` | what the pressure starts from | Zero: 2.0e-1 vs 2.3e-2 (1xV22, 64^3). **Extrapolated is harmful** (div/\|D\| 2.5 vs 2.3e-2): not used in any preset |
| `projection.lag`, `lag_sweeps` | 1, 0 | lag >= 1 | project every N-th step; `lag_sweeps` smoothing sweeps in between | lag 2: div/\|D\| 0.35; lag 2 + 2 sweeps 2.9e-2 (vs 3.7e-3); halves projection cost on average |
| `sim_rate: Option<SimRate{hz}>` | `None` | hz > 0 | simulate at a fixed rate, blend the last two density states for display (`SimClock`, `StateBlend`, `FluidSystem::step_blended`) | blend at alpha 0.5 equals the mean of the two states (error 1e-38; test asserts < 1e-7); 0 and 1 reproduce the endpoints; 60 fps render / 30 Hz sim = 60 steps per 120 frames |
| `sim_scale` | 1 | 1, 2, 4 | `ScaledFluid` simulates on dims/scale and resamples through an `Upsampler` hook (default `TrilinearUpsampler`; hook is the seat for the separate learned upscaler) | trilinear x2 exact on constants and linear ramps (0 error); 64^3 plume vs 32^3 sim + upsample: species L1 0.40 (smoke is chaotic), total smoke +4.5 % |
| `advection.trace` | `Rk2` | `Euler, Rk2, Rk3` | backtrace integrator | rotating blob: trace order moves the error < 3 % (diffusion dominates); advect ms at 64^3 Euler 0.042 / RK2 0.055 / RK3 0.063 |
| `advection.interp` | `Linear` | `Linear, Cubic` | limited Catmull-Rom (64 taps) sharpens | blob peak 0.80 -> 0.97, L1 error 0.755 -> 0.284; 0.128 ms vs 0.055 at 64^3 |
| `advection.mc_strength` | 1 | 0..1 | MacCormack correction strength | hot plume roughness of v: SL 0.157, MacCormack 0.524 (stripes), strength 0.5 -> 0.228, BFECC 0.376. Species MC unchanged by default |
| `FluidConfig.velocity_scheme / species_scheme` | SL / MC | `SemiLagrangian, MacCormack, Bfecc` | BFECC sharpens like MC; velocity MC/BFECC create grid-scale stripes (above) | blob peak MC 0.95, BFECC 0.97 vs SL 0.80; BFECC 0.127 ms vs 0.055 |
| `turbulence: Option<Turbulence>` | `None` | strength, wavelength, octaves, drift, species_mask, mask_fraction, seed | divergence-free random-phase forcing: NOT physical turbulence, no cascade | hot plume 48^3, strength 12, mask 5 %: KE x1.42, roughness 0.174 -> 0.277, div/\|D\| unchanged (1.3e-2); bit-identical between runs |
| `viscosity_iters` (existing) | 20 | 1..256 | Jacobi iterations of implicit viscosity | shear decay vs analytic: 1 it 59 % error, 4: 47 %, 16: 20 %, 64: 1.4 %, 256: 0.6 % |

Liquids (`nf_liquid`, `LiquidQuality`, `LiquidConfig::with_quality`): `particles_per_cell` 4/8/16 (the
seeder now honours any value: k^3 lattice with an evenly spread subset; 8 gives the old placement), `flip_ratio`
0.90..0.98, `substeps` (Fixed 1, 2, Adaptive), `projection` cycles, `viscosity_iters`; `ParticleBlend` interpolates
positions between two states (`Lerp`, midpoint error 0; `Extrapolate` along velocity). Dam break 64x32x32, GPU ms
per step: fastest 0.26 (62 k particles), fast 0.37, balanced 1.02 (126 k), faithful 2.16, max 3.33 (251 k);
volume drift 0.22 / 0.23 / 0.068 / 0.067 / 0.053 (ppc 4 leaves holes: drift is mostly sparse sampling).
`LiquidSystem::step_timed` returns GPU ms.

## Presets (`FluidPreset::of(QualityLevel)`)

| level | projection | other | 128^3 plume ms (min) | RT 128^3 | pillars 128^3 | error vs faithful (plume / RT / pillars, 128^3) | max div/\|D\| plume 128^3 |
|---|---|---|---|---|---|---|---|
| Fastest | 1xV22 | cull(1e-3) + f16 velocity & species + Euler | 1.36 | 1.78 | 1.84 | 0.45 / 0.16 / 0.025 | 0.33 |
| Fast | 1xV22 | Euler | 1.42 | 1.41 | 1.42 | 0.45 / 0.17 / 0.025 | 0.32 |
| Balanced | 1xV22 | - | 1.48 | 1.49 | 1.48 | 0.11 / 0.14 / 1.8e-3 | 0.23 |
| Faithful (default) | 2xV22 | - | 1.79 | 1.95 | 1.95 | 0 | 1.1e-2 |
| Max | 3xV22 | W-cycle (1 level) + RK3 | 2.91 | 2.94 | 2.91 | 0.07 / 0.14 / 1.4e-2 | 8.7e-4 |

Times re-measured on the fused build (2026-12-21 afternoon, `bench_settings`, min over 5 alternating rounds, GPU at 2-16 % before the
run); errors and divergence came out the same as the first run. The first run (pre-fusion) had 1.55 / 1.70 / 1.74 / 2.23 / 3.32 ms on the
plume. Medians are steadier than these minima: plume 1.79 / 1.46 / 1.52 / 1.83 / 2.96 ms, so on the plume Fastest has the lowest minimum
and one of the highest medians.

Errors are species L1 against the Faithful run after 130 steps of a chaotic scene (RT and plume diverge
trajectory-wise from any perturbation, hence the large plume/RT figures: Max also shows 0.07/0.14 for that
reason). Mass: RT closed-box drift is -2.2e-6 (faithful), -7.8e-3..-3.8e-2 at Fastest/Fast. All 64^3 and 128^3 rows,
medians and fps are in `sim/out/bench/settings.csv`.

Honest reading: the projection cycle count is what buys speed (one V(2,2) cycle is 0.47 ms of a 2.0 ms step at 128^3, about 23 %;
22-25 % in the first run). Culling and f16 reads did NOT pay at default tile thresholds on these scenes (Fastest is not faster than
Balanced except in the plume's minimum); culling pays on a sparse plume with an aggressive species threshold (1.44x whole
step). One option at a time on the Faithful plume (`nf_final presets`, three runs of 3 interleaved rounds, medians, 128^3 / 64^3, change in
step time): default culling +14 % / +20 %, culling with species threshold 1e-2 and the speed test off -17 % / +12 %, f16 velocity +4 % / +5 %,
f16 species +0 % / +4 %, f16 both +13 % / +18 %, W-cycle (1 level) +14 % / +46 %, lag 2 -3 % / +0 %, lag 2 with 2 sweeps -2 % / +0 %,
early-out 0.1 -6 % / +9 %. Each cycle saved costs divergence (2.0e-3 -> 2.3e-2 at 64^3) and the plume is the most sensitive.

## Limitations

- The divergence kernel, smoothing sweeps and the projection are not culled; the projection is the floor of a
  culled step (about 0.9-1.2 ms at 128^3).
- No f16 master storage, no f16 multigrid coarse levels, no fused smoother: a red-black sweep pair in one dispatch (8^3 tiles, the first colour recomputed on a one-cell
  ring) was built and measured 1.8x slower per sweep pair at 128^3 on the 4090 (the level stays in its 72 MB L2), then
  removed (`NOTES.md`, "Dispatch fusions").
- A series (harmonic) coarse-beta variant was implemented and removed: layered 0.643 vs 0.183, checkerboard unchanged.
- `Extrapolated` warm start, half-res solve and lagged projection are available but unhelpful in the measured scenes.
- `sim_scale > 1` is a `ScaledFluid` wrapper, not an in-place option of `FluidSystem`; presets leave it at 1.
- Timings are from a shared GPU; repeat alone before quoting.
