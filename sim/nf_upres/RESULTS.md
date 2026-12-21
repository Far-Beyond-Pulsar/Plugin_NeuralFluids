# nf_upres: opt-in neural detail upscaler (2x / 4x) for the fluid density field

Simulate at a coarse resolution, reconstruct a finer density field for rendering. A speed-for-exactness trade the
user switches on; nothing in the solver changes. Every number below comes from a run on this machine (CPU training,
RTX 4090 for the GPU parts, shared with other work, so GPU times are indicative). Nothing is committed.

**Summary (honest).** On held-out *scenes* where the coarse input is the box filter of a 128^3 simulation, the net beats
cubic interpolation (with the same conservation correction) by 21-22 % L1 on smoke plumes, hot plumes and gas pours at 2x (15 % over every non-slab family including Rayleigh-Taylor) and by 15-23 % at 4x,
and restores much of the spectrum between the coarse grid's Nyquist and about twice it. It does **not** hold up when the
coarse input is a real low-resolution simulation: there the net is about 0.5 % (2x) to 1-4 % (4x) *worse* than cubic, because the
coarse simulation's own error (different curls, different plume shape) is 3-5x larger than anything interpolation can fix.
The 0.5 ms GPU target is met only by the cheap 4x net, which is itself not better than cubic on two of six scene families.
Big headline gains on `wind_pillars` come from a learned prior for sharp grid-aligned smoke slabs and should not be generalised.

## What is built

| file | what |
|---|---|
| `src/resample.rs` | `box_down` (conservative), trilinear / Catmull-Rom `upsample`, `shift_to_mean`, `conserve` (the analytic correction), `conservation_error` |
| `src/model.rs` | `Config`, `Model`: forward / backward (reuses `nf_neural::net::kern` conv3d kernels, made `pub` by changing `mod kern` to `pub mod kern`; the only edit outside this crate besides the workspace `members` line), pixel-shuffle head, `NUP1` weight file, `Model::upscale` (the CPU reference) |
| `src/data.rs`, `src/scenegen.rs` (feature `gen`) | `.nfd` data format, six randomised `nf_solver` scene families |
| `src/train.rs`, `src/bin/train.rs` | crop sampler, loss, Adam training (binary `upres_train`) |
| `src/metrics.rs`, `src/bin/eval.rs` | L1 / RMSE / PSNR / gradient error, FFT power spectrum, detail agreement; held-out evaluation (`upres_eval`) |
| `src/bin/render_cmp.rs` | side-by-side renders through `nf_render` (`upres_render_cmp`) |
| `src/gpu.rs`, `shaders/*.wgsl` | `Upscaler`: prep, conv (shared-memory weights), finalize (baseline + residual + conservation), blend |
| `tests/gpu_parity.rs` | GPU vs CPU parity (4 configurations), blend linearity |
| `examples/bench_gpu.rs`, `examples/coarse_sim.rs` (feature `gen`) | GPU timing; the real-coarse-simulation test |
| `weights/` | `up2x.nfw` (= `r2_h16x2`), `up4x.nfw` (= `r4_h16x2`) plus every trained variant, 15 KB to 142 KB each |

Binaries are named `upres_*` because `nf_neural` already has a `train` binary and both land in the shared target directory
(same file name would overwrite each other; renamed). Tests: `cargo test -p nf_upres --release`
(9 unit tests incl. a finite-difference gradient check of the whole net + shuffle chain, conservation exactness, FFT Parseval;
5 GPU tests, ~30 s because they run one device at a time). `--features gen` adds the solver-dependent pieces.

## Data

Generated with `upres_gen_data` (about 2 s per scene on the 4090): `nf_solver` at **128^3**, MG 2xV(2,2), semi-Lagrangian velocity,
MacCormack species. 90 scenes, 10 frames each (12 for the first ten vortex rings), 920 frames, **5.2 GB** in `out/upres_data/`
(under the 8 GB limit). Per frame: species fraction as u16, cell-centred velocity box-filtered to 64^3 as i16; per scene the solid mask.

| family | scenes | what varies |
|---|---|---|
| smoke_plume | 26 | 1-3 sphere/box emitters, smoke density 0.55-1.05 vs ambient 1.2 (buoyancy), dissipation 0-0.3, vorticity confinement 0-1.6, optional viscosity, 0-2 sphere/box/capsule colliders, initial velocity noise 0-0.2 m/s |
| hot_plume | 18 | gas density 0.15-0.5, dissipation 0.1-0.4, same variations |
| vortex_ring | 14 | 1-2 tilted Hill vortices, radius, speed, noisy smoke boundary |
| wind_pillars | 16 | wind 1.5-3 m/s through 3-6 box/capsule pillars, 3-6 smoke slabs of 1.5-4 cells thickness |
| rayleigh_taylor | 8 | density ratio 2-4, six random modes, closed box |
| gas_pour | 8 | heavy gas pouring over a ledge onto random boxes, open top |

Frames are taken from the later part of each run (t = 1.0-5.2 s depending on the family; RT 0.65-1.3 s). **Held out: whole scenes**, every scene with
`seed % 5 == 4` (15 scenes, 154 frames; 75 scenes, 766 frames for training). Coarse inputs are made by `box_down` (exactly conservative) of the
fine field at 2x (64^3) or 4x (32^3); the net also sees the coarse solid fraction (and optionally coarse velocity); the fine solid mask is used only in
the conservation step.

Caveats on the data: same solver, same six families for training and held-out scenes, so "held out" means unseen seeds, not unseen kinds of flow.
The solver at 128^3 is itself diffusive (semi-Lagrangian velocity), which limits how much detail exists to recover.

## Architecture

Fully convolutional at COARSE resolution: `conv3x3x3(in -> H) LeakyReLU, conv(H -> H) LeakyReLU, conv(H -> r^3)` (linear head, zero
initialised so training starts at the baseline). Input channels: coarse density, coarse solid fraction, (optional) 3 velocity components / 3.
The `r^3` head channels are pixel-shuffled onto the children of each coarse cell.

Output for the children of coarse cell `c`: `f = CatmullRom(c) + (c - mean(CatmullRom children)) + (head - mean(head))`, i.e. a
*residual over cubic* whose per-parent mean is exactly zero (inside the net, so training sees it), followed by the analytic correction
`conserve`: clamp to >= 0, zero the fine solid cells, then scale the children multiplicatively so their mean is exactly the coarse value
(zeros stay zero; if everything was clamped to zero the value is spread evenly over the non-solid children). Conservation is therefore exact up to f32 rounding and
needs no network behaviour.

| variant | params | MAC / coarse cell | MAC / fine voxel (counts the convs only) |
|---|---|---|---|
| `r2_h8x2` (H=8) | 3 912 | 3 888 | 486 |
| `r2_h8x2_vel` | 4 560 | 4 536 | 567 |
| **`r2_h16x2` (shipped 2x)** | 11 272 | 11 232 | 1 404 (2.94 GMAC per 64->128 upscale) |
| `r2_h24x2` | 22 088 | 22 032 | 2 754 |
| `r4_h8x2` | 16 064 | 15 984 | 250 |
| **`r4_h16x2` (shipped 4x)** | 35 520 | 35 424 | 554 (1.16 GMAC per 32->128 upscale) |

Baseline cost for comparison: the interpolation + conservation passes (about 0.12 ms at 128^3 output).

## Training

Pure Rust on the 16-core CPU (shared; 3 runs sometimes in parallel). Batch 8 random crops (32 coarse cells per side at 2x, 20 at 4x) of random
train frames, biased to occupied regions, random x/z flips; Adam, lr 2e-3 with 50-step warm-up and cosine decay to 2 %, gradient-norm clip 5, 6000 steps
(`r2_h24x2`: 4000). Loss = L1 on the post-clamp fine field + 0.5 x L1 of its finite-difference gradient, counted only on the interior of each crop (margin = receptive field,
so crop borders cannot differ from full-domain inference). Validation = 48 fixed held-out crops. Wall time 8 min (H=8) to 20 min (H=24) per run.

Validation loss (L1 + 0.5 grad-L1 per crop), cubic baseline on the same crops for reference; step: val loss:

| run | baseline | 500 | 1000 | 2000 | 3000 | 4000 | final (best step) |
|---|---|---|---|---|---|---|---|
| `r2_h8x2` | 0.01891 | 0.01515 | 0.01482 | 0.01440 | 0.01380 | 0.01360 | 0.01332 (5900) |
| `r2_h8x2_vel` | 0.01891 | 0.01583 | 0.01503 | 0.01445 | 0.01400 | 0.01368 | 0.01350 (5900) |
| `r2_h16x2` | 0.01891 | 0.01440 | 0.01370 | 0.01313 | 0.01269 | 0.01242 | 0.01222 (5900) |
| `r2_h24x2` (4000 steps) | 0.01891 | 0.01384 | 0.01330 | 0.01241 | 0.01195 | 0.01183 | 0.01183 (4000) |
| `r4_h8x2` | 0.03641 | 0.03157 | 0.03118 | 0.03032 | 0.02994 | 0.02936 | 0.02895 (6000) |
| `r4_h16x2` | 0.03641 | 0.03095 | 0.02916 | 0.02856 | 0.02781 | 0.02746 | 0.02720 (5700) |

(`*_bal` runs use a per-crop loss weight and a different scale: 0.00477 -> 0.00367 for `r2_h8x2_bal`, 0.00543 -> 0.00416 for `r4_h16x2_bal`.)
Curves are in `out/nf_upres/curve_<run>.csv`, logs in `out/train_<run>.log`. Curves are still falling slowly at the end (no overfitting visible; one seed per variant, none repeated).

## Held-out results (154 frames of 15 unseen scenes, 128^3 fine grid)

Shipped 2x net (`r2_h16x2`, input 64^3), full table in `out/nf_upres/eval_r2_h16x2.md`:

| method | L1 | RMSE | PSNR dB | grad L1 | L1 on smoke voxels | max coarse-mean error | worst total-mass error | min value | density inside solids |
|---|---|---|---|---|---|---|---|---|---|
| trilinear (raw) | 1.187e-2 | 4.922e-2 | 33.72 | 2.414e-2 | 5.209e-2 | 3.02e-1 | 1.6e-8 | 0 | 5.4e-3 |
| cubic (raw) | 1.093e-2 | 4.429e-2 | 35.24 | 2.353e-2 | 4.672e-2 | 1.68e-1 | 3.2e-3 | -0.128 | 5.4e-3 |
| trilinear + conserve | 8.589e-3 | 4.097e-2 | 35.90 | 2.123e-2 | 4.297e-2 | 3.0e-7 | 1.2e-8 | 0 | 0 |
| cubic + conserve | 8.438e-3 | 3.994e-2 | 36.33 | 2.049e-2 | 4.216e-2 | 3.0e-7 | 1.3e-8 | 0 | 0 |
| **NET** | **4.283e-3** | **2.326e-2** | **40.38** | **1.231e-2** | **1.906e-2** | 3.0e-7 | 2.9e-8 | 0 | 0 |

Two things are visible straight away: (1) most of the gain of "cubic + conserve" over "cubic (raw)" is the correction itself (it removes
negative density, leakage into solids and the 17 % per-cell mean error); (2) the aggregate NET gain (-49 % L1) is dominated by `wind_pillars`.

Per family, mean L1 (NET vs cubic + conserve), 2x shipped net | 4x shipped net:

| family | frames | 2x cubic+c | 2x NET | 2x change | 4x cubic+c | 4x NET | 4x change |
|---|---|---|---|---|---|---|---|
| smoke_plume | 50 | 2.585e-3 | 2.025e-3 | -21.7 % | 5.357e-3 | 4.573e-3 | -14.6 % |
| hot_plume | 30 | 8.050e-4 | 6.364e-4 | -20.9 % | 1.720e-3 | 1.330e-3 | -22.7 % |
| vortex_ring | 24 | 1.813e-4 | 1.433e-4 | -21.0 % | 4.648e-4 | 3.574e-4 | -23.1 % |
| wind_pillars | 30 | 2.056e-2 | 2.593e-3 | -87.4 % | 4.284e-2 | 1.664e-2 | -61.2 % |
| rayleigh_taylor | 10 | 4.955e-2 | 4.351e-2 | -12.2 % | 9.027e-2 | 8.773e-2 | -2.8 % |
| gas_pour | 10 | 2.946e-3 | 2.287e-3 | -22.4 % | 6.107e-3 | 4.966e-3 | -18.7 % |

Excluding `wind_pillars`, frame-weighted: 2x L1 5.506e-3 -> 4.692e-3 (**-14.8 %**), RMSE -10.6 %; 4x L1 1.044e-2 -> 9.710e-3 (-7.0 %, dominated by RT's large absolute error), RMSE -5.0 %.
`wind_pillars` are 1.5-4-cell-thick grid-aligned smoke slabs from the emitters; the net learned their profile (a box); it is a prior of this scene family, not a general sharpening ability.

Shipped 4x net (`r4_h16x2`, input 32^3): L1 1.106e-2 vs 1.675e-2 for cubic + conserve (-34.0 %, -26.2 % RMSE, -21.4 % grad L1), PSNR 33.37 vs 30.94 dB; conservation 6.6e-7 max coarse-mean error (1.6e-6 for the baselines, f32 rounding on 64 children).

Variants, NET vs cubic + conserve, L1 change (all held-out frames | excluding wind_pillars | RMSE change excluding wind):

| run | all | excl. wind | RMSE excl. wind |
|---|---|---|---|
| `r2_h8x2` | -42.3 % | -4.4 % | -3.0 % |
| `r2_h8x2_bal` (per-crop balanced loss) | -41.1 % | -4.1 % | -2.4 % |
| `r2_h8x2_vel` (+ coarse velocity) | -45.0 % | -7.1 % | -4.7 % |
| **`r2_h16x2`** | -49.2 % | **-14.8 %** | -10.6 % |
| `r2_h24x2` (4000 steps) | -46.9 % | -10.6 % | -6.2 % |
| `r4_h8x2` | -18.4 % | **+11.7 %** (worse than cubic) | +16.8 % |
| **`r4_h16x2`** | -34.0 % | -7.0 % | -5.0 % |
| `r4_h16x2_bal` | -31.8 % | -3.1 % | -2.6 % |

Reading it: capacity matters (H=8 -> 16 triples the plume gain); H=24 trained for fewer steps did not beat H=16 (single seeds, differences of this size are not
established); balancing the loss across families did not help; velocity input gave a small gain on box-filtered inputs only. The cheap 4x net (`r4_h8x2`) is worse than cubic on
vortex rings (+17 %) and Rayleigh-Taylor (+19 %), better on the others.

### Spectrum (does it restore energy or hallucinate noise?)

Ratio E(method)/E(truth) of the radial power spectrum of the 128^3 density, summed per band of |k| (60 frames; coarse grid Nyquist k = 32 at 2x, 16 at 4x):

| 2x | k 1-8 | k 9-16 | k 17-32 | k 33-64 |
|---|---|---|---|---|
| trilinear (raw) | 0.960 | 0.741 | 0.350 | 0.089 |
| cubic (raw) | 0.990 | 0.897 | 0.566 | 0.133 |
| cubic + conserve | 0.995 | 0.959 | 0.788 | 0.396 |
| NET (`r2_h16x2`) | 0.999 | 0.995 | 0.962 | 0.753 |

| 4x | k 1-4 | k 5-8 | k 9-16 | k 17-32 | k 33-64 |
|---|---|---|---|---|---|
| cubic (raw) | 0.972 | 0.841 | 0.510 | 0.128 | 0.046 |
| cubic + conserve | 0.984 | 0.913 | 0.744 | 0.349 | 0.183 |
| NET (`r4_h16x2`) | 0.995 | 0.976 | 0.922 | 0.597 | 0.478 |

For smoke and hot plumes alone (the most relevant case) the NET band ratios at 2x are 1.00 / 1.00 / 0.95 / 0.52 (cubic + conserve 1.00 / 0.97 / 0.80 / 0.41): it restores the
band between the coarse Nyquist and about twice it, and recovers only part of what lies beyond (at 4x on plumes the top band k 33-64 is 0.15 for NET vs 0.20 for cubic + conserve:
the net does not add the highest frequencies there). No band of the shipped nets exceeds 1 by more than a few percent (the smaller `r2_h8x2` overshoots the top band of `vortex_ring` at 1.30; the shipped `r2_h16x2` is 0.93 there). It is not injecting noise: the residual the net adds ("detail" = NET minus the shifted cubic baseline) has cosine **0.70** with the true detail (truth minus baseline) at 2x
(0.64 at 4x), energy ratio 0.48 (it adds about half the energy of the true detail, i.e. it under- rather than over-shoots), and removes 51 % (2x) / 43 % (4x) of the squared detail error (residual ratio 0.49 / 0.57).
A mean-regression L1 loss is conservative by construction; it does not generate plausible-but-wrong high-frequency texture (this was not tried with an adversarial or perceptual loss, which would).

## Rendered comparison (`nf_render`, 480x360, 4 spp, extinction = 6 x density, same camera)

`out/nf_upres/sheet_<run>_<scene>.png` (looked at). Each sheet: row 1 = coarse grid rendered directly (trilinear in the renderer) | cubic + conserve | NET | true 128^3 simulation;
row 2 = 2x nearest zoom of the centre; row 3 = 4 x |render - true render| for the first three columns. Mean 8-bit |render - true render|, coarse | cubic | NET, shipped nets:

| scene (held out) | 2x (`r2_h16x2`) | 4x (`r4_h16x2`) |
|---|---|---|
| smoke_plume_04 | 0.932 / 0.165 / 0.131 | 1.629 / 0.371 / 0.362 |
| smoke_plume_14 | 2.030 / 0.468 / 0.350 | 5.604 / 1.371 / 1.135 |
| hot_plume_04 | 0.252 / 0.076 / 0.043 | 0.836 / 0.335 / 0.161 |
| vortex_ring_04 | 0.012 / 0.008 / 0.007 | 0.028 / 0.019 / 0.016 |
| vortex_ring_09 | 0.029 / 0.013 / 0.011 | 0.091 / 0.052 / 0.036 |
| wind_pillars_04 | 7.231 / 3.754 / 1.093 | 17.184 / 6.488 / 2.796 |
| rayleigh_taylor_04 | 2.320 / 0.613 / 0.585 | 4.123 / 1.347 / 1.344 |
| gas_pour_04 | 1.573 / 0.608 / 0.491 | 3.635 / 1.465 / 1.237 |

My reading of the images: the large visible step is coarse -> cubic + conserve (the coarse grid is visibly blurry, especially at 4x); NET vs cubic + conserve is a small, real,
mostly edge-sharpening improvement on plumes that is hard to see without the difference row, a clear improvement on the wind slabs, and nothing visible on Rayleigh-Taylor.
The error rows show remaining error along thin filaments and plume edges that neither interpolation nor the net recovers.

Other images: `peek.png` (max-projection contact sheet of 12 data scenes), `coarsesim_<run>_f<family>_s<seed>.png` (see next section).

## The honest limit: a real coarse simulation is not a box-filtered fine one

`examples/coarse_sim.rs` runs the same held-out plume scene (same seed, same emitters, same metres) on a 64^3 (or 32^3) grid and on 128^3, upscales the coarse *simulation output*, and compares
with the 128^3 simulation (`out/coarse_sim_results.txt`). L1 against the 128^3 simulation, cubic + conserve | NET, and for the same scene the training-style input (box filter of the 128^3 field):

| | real coarse sim, cubic / NET | box-filtered truth, cubic / NET |
|---|---|---|
| 2x, smoke_plume seeds 4, 9, 14, 19, 24 | 9.68e-3 / 9.72e-3, 5.38e-3 / 5.44e-3, 3.19e-2 / 3.21e-2, 2.77e-3 / 2.79e-3, 8.80e-3 / 8.87e-3 | 2.23e-3 / 1.80e-3, 1.57e-3 / 1.36e-3, 6.60e-3 / 5.17e-3, 7.3e-4 / 6.5e-4, 2.94e-3 / 2.48e-3 |
| 2x, hot_plume seeds 4, 9, 14 | 2.72e-3 / 2.71e-3, 7.67e-3 / 7.72e-3, 6.83e-4 / 6.83e-4 | 7.9e-4 / 6.1e-4, 1.49e-3 / 1.20e-3, 2.8e-4 / 2.0e-4 |
| 4x, smoke_plume seeds 4, 9, 14, 19, 24 | 1.07e-2 / 1.10e-2, 7.19e-3 / 7.38e-3, 4.24e-2 / 4.34e-2, 4.38e-3 / 4.46e-3, 1.25e-2 / 1.30e-2 | 4.0e-3 / 3.8e-3, 2.8e-3 / 2.5e-3, 1.36e-2 / 1.21e-2, 1.4e-3 / 1.2e-3, 5.8e-3 / 4.8e-3 |
| 4x, hot_plume seeds 4, 9, 14 | 4.67e-3 / 4.63e-3, 1.05e-2 / 1.07e-2, 2.02e-3 / 2.03e-3 | 1.8e-3 / 1.2e-3, 3.1e-3 / 2.6e-3, 6.4e-4 / 4.3e-4 |

the error of a real coarse simulation against the fine one is 3-5x the error of the box-filtered input, because the two simulations diverge (a coarse run has no small curls and a slightly different plume);
the net, trained on box-filtered inputs, adds nothing there (+0.5 % L1 on average at 2x, +1-4 % at 4x on the smoke plumes) and cannot be said to help. Looking at `coarsesim_r2_h16x2_f0_s14.png`
(coarse | cubic | NET | 128^3): the 128^3 run contains curls on the right side of the plume that exist in neither the coarse simulation nor either upscale.
Training on pairs (real coarse simulation of a scene, fine simulation of the same scene) would be the fix for the statistics gap, but cannot fix the divergence of chaotic trajectories;
that was not attempted.

**What the net cannot do.** It cannot recover features the coarse simulation never had (vortices that were not resolved, filaments thinner than the coarse cell that left no trace in the box average, a plume that took a different path). Any detail it does add is
statistically plausible given the training families, not physically derived from the flow: on held-out box-filtered inputs it removes about half of the squared detail error, so it is right more often than not, not always. It is
also a per-frame, stateless filter: temporal coherence of the added detail was not measured (the blend helper interpolates two upscaled states linearly, which is exact and mass-preserving but is not a physical interpolation).

## GPU inference

`Upscaler` (`src/gpu.rs`): four kernels (`prep`: input tensor and coarse solid fraction; `conv` per layer: 3x3x3, one thread = one coarse cell x 8 output channels, the workgroup's weights staged once in shared memory as vec4;
`finalize`: Catmull-Rom of the r^3 children from a shared 8^3 tile, shift, residual, clamp, solid mask, renormalise; `blend`), all in one compute pass and one submit, scratch buffers cached per dims, weights in one storage buffer.

```rust
let up = Upscaler::from_file(&gpu, "nf_upres/weights/up2x.nfw")?;
let fine: wgpu::Buffer = up.upscale(&gpu, &coarse_density_buf, [64, 64, 64]);   // GPU to GPU, f32 [z][y][x], 128^3
up.upscale_into(&gpu, &coarse, dims, Some(&fine_solid_u32), None /*velocity*/, &out); // optional fine solid mask (1 = solid)
up.encode(&gpu, &mut encoder, &coarse, dims, solid, vel, &out);                  // record into the caller's encoder instead
let mid = up.blend(&gpu, &fine_a, &fine_b, 0.3, fine_len);                       // temporal interpolation: a + (b - a) * t
up.encode_blend(&gpu, &mut enc, &a, &b, t, count, &out);
```

Parity (`tests/gpu_parity.rs`, random weights, all four configurations; limit rel diff < 1e-4): max |CPU - GPU| / max value = **3.8e-7** (r=2), **1.1e-6** (r=2, velocity + solid mask), **7.1e-7** (r=4),
**4.3e-7** (r=4 + solid); GPU output conservation error 2.4e-7 / 3.6e-7. Blend matches the lerp to < 1e-6.

Timing (`examples/bench_gpu`, RTX 4090, **shared with other agents' work**, so noisy by ~10-20 %; median of 9 x 40 back-to-back submits then sync, "single" = one submit + sync latency; own CPU jobs were stopped during these):

| net | coarse -> fine | back-to-back | single submit+sync | MAC / fine voxel |
|---|---|---|---|---|
| `r2_h8x2` | 64^3 -> 128^3 | 0.65-0.71 ms | 0.74 ms | 486 |
| `r2_h8x2` | 32^3 -> 64^3 | 0.14 ms | 0.30 ms | 486 |
| `r2_h8x2_vel` | 64^3 -> 128^3 | 0.70 ms | 0.76 ms | 567 |
| **`r2_h16x2` (shipped 2x)** | 64^3 -> 128^3 | **1.56-1.88 ms** | 1.71 ms | 1 404 |
| `r2_h16x2` | 32^3 -> 64^3 | 0.32 ms | 0.51 ms | 1 404 |
| `r2_h24x2` | 64^3 -> 128^3 | 4.2 ms | 4.9 ms | 2 754 |
| `r4_h8x2` | 32^3 -> 128^3 | **0.42-0.48 ms** | 0.59 ms | 250 |
| **`r4_h16x2` (shipped 4x)** | 32^3 -> 128^3 | **0.77-0.91 ms** | 0.78 ms | 554 |
| `r4_h16x2` | 16^3 -> 64^3 | 0.30 ms | 0.38 ms | 554 |

The target (< 0.5 ms at 128^3 output) is **met only by `r4_h8x2`** (and that net is worse than cubic on two families). The shipped nets are 1.6x (4x) and 3x (2x) over it; `r2_h8x2` is 0.65 ms.
Conv throughput is 2.4-3.8 TFLOP/s effective (no tensor cores, plain WGSL), far below the card's peak: the convs are not tuned beyond the shared-memory vec4 layout (16 outputs per thread, `NF_UPRES_NV=4`, was measured slower; the finalize pass went from 0.47 to 0.12 ms with the shared tile).
For scale: stages of `r2_h8x2` at 64 -> 128 were about prep 0.05 ms, convs 0.55 ms, finalize 0.12 ms. Whether the upscale beats simulating at the fine resolution: using the solver notes' numbers (not re-measured here; MG 2xV(2,2) whole step 2.72 ms at 128^3, 0.96 ms at 64^3), a 64^3 step plus the shipped 2x net is about 0.96 + 1.7 = 2.7 ms, i.e. break-even with simulating at 128^3; with `r2_h8x2` it is about 0.96 + 0.7 = 1.7 ms. A 32^3 step was not measured. The fine run also has the physics the net cannot add.

## Weights

`weights/*.nfw`: `NUP1` little-endian: magic, u32 r, u32 flags (velocity), u32 hidden count, hidden widths, then f32 `[cout][cin][27]` weights and `[cout]` bias per conv layer in order (the last conv has `r^3` outputs).
`Model::save / load`. `up2x.nfw` / `up4x.nfw` are byte-identical copies of the round-1 density-only nets `r2_h16x2` / `r4_h16x2` (nothing loads them by default; see the round-2 "Nets" section); the velocity variant needs the coarse cell-centred velocity (`[3][n]`) at the coarse grid.

## Reproduce

```
CARGO_TARGET_DIR=D:/cargo-target/nf-sim
cargo run -p nf_upres --release --features gen --bin upres_gen_data -- out/upres_data all 10
cargo run -p nf_upres --release --bin upres_train -- --r 2 --hidden 16,16 --steps 6000 --out nf_upres/weights/r2_h16x2.nfw
cargo run -p nf_upres --release --bin upres_train -- --r 4 --hidden 16,16 --steps 6000 --out nf_upres/weights/r4_h16x2.nfw
cargo run -p nf_upres --release --bin upres_eval -- --weights nf_upres/weights/r2_h16x2.nfw      # out/nf_upres/eval_*.md, spectrum_*.csv
cargo run -p nf_upres --release --bin upres_render_cmp -- --w nf_upres/weights/r2_h16x2.nfw      # out/nf_upres/sheet_*.png
cargo run -p nf_upres --release --features gen --example coarse_sim -- nf_upres/weights/r2_h16x2.nfw 0 4 9 14
cargo run -p nf_upres --release --example bench_gpu -- nf_upres/weights/r2_h16x2.nfw 64
cargo test -p nf_upres --release
```

## Not done / not verified

* One training seed per variant; differences of a few percent between variants are not established. The `r2_h24x2` run had fewer steps than the others.
* No out-of-family test (different solver settings, liquids, other resolutions' physics); the net may behave differently on, say, a different advection scheme. No training on real coarse-simulation pairs.
* The upper bound of 1 is not enforced (the conservation scaling can push a child above the parent's value in thin features); the species fraction is not clamped above.
* Only the first species channel (single-species smoke/gas) was used; multi-species mixing would need one pass per species or a multi-channel net.
* Temporal behaviour (flicker of the added detail between frames, and quality of `blend` against a real intermediate step) not measured.
* The renderer is fed the fine density as extinction through `nf_render` only in the comparison tool; there is no integration into `FluidSystem` or the Helio plugin, and the plugin / helio-architecture rules were not touched (this crate is standalone in `sim/`).
* The GPU is shared; timings are indicative, and no timestamp queries are used. 3x the effective throughput might be reachable with a tiled/subgroup conv; not attempted.
* Workspace side effects: `sim/Cargo.toml` members line, `nf_neural/src/net.rs` (`pub mod kern`), and `sim/Cargo.lock` (cargo added lock entries for `nf_upres`'s dependencies).

---

# Round 2: training on real coarse simulations with scale-nudged pairs

Everything above (round 1) is kept unchanged. Round 1 trained on box-filtered fine fields; this round trains on what the
net sees in use. One caveat first: the 75 round-1 training scenes were deleted from `out/upres_data/` to stay within disk
(5.2 GB -> 0.9 GB, the 15 held-out scenes kept); round-1 weights and tables stay, but its training set is regenerated with `upres_gen_data`.

## Data (`out/upres_pairs/`, `.nfp`, 270 files, 7.0 GB)

For every scene/seed (same 90 scenes and the same `seed % 5 == 4` held-out rule: 15 held-out scenes) and for each of
r = 2 (64^3 -> 128^3, nudge density + velocity, "m0"), r = 4 (32^3 -> 128^3, "m0") and r = 2 velocity-only nudge ("m1"):
the coarse simulation runs freely with the real solver and the same scene parameters (`scenegen::build_n`, every family
now builds on any grid); the 128^3 simulation of the same scene runs beside it and after every step both are advanced
and the fine fields are relaxed toward the coarse ones on the GPU (`src/nudge.rs`, `shaders/nudge.wgsl`, writes the solver's own
buffers, no solver edit):

- density: `hi += alpha * trilinear_up(coarse - boxfilter(hi))` (not in solid cells, clamped to [0,1]);
- velocity (every MAC face, per axis): the same with the mean of the r x r fine faces on the coarse face plane as the lowpass; faces touching a solid are skipped. The next projection removes the divergence the correction adds.

alpha = 0.5 per step (density and velocity). Saved: 10 frames per scene at the round-1 steps: the real coarse density (u16),
real coarse cell-centred velocity (i16), the nudged fine density (u16, zero-run-length coded), fine solid mask.
Mean |box(nudged hi) - coarse| at the last frame (r2, m0): smoke 2.6e-3, hot 3.6e-3, vortex ring 2.2e-4, wind pillars 5.5e-3,
gas pour 6.9e-3, **Rayleigh-Taylor 5.4e-2** (the nudge does not hold the mixing layer together there; its pairs are the
least consistent). In a quick check on smoke seed 0, alpha 0.3 left 6.9e-3, 0.6 left 9e-4, 1.0 left 6e-4: stronger nudging ties the two more tightly
(only alpha 0.5 was used for data and no alpha sweep of the *trained* result was made; nor was the effect of nudging on the realism of the fine detail judged beyond the renders below).

## Nets

Same architecture as `r2_h16x2`/`r4_h16x2` (3 conv layers, 16-16 hidden, residual over Catmull-Rom, analytic conservation: children mean == coarse
exactly, non-negative, zero in solids) with the **velocity input channels on** (5 input channels). Same CPU trainer (6000 steps, batch 8,
loss L1 + 0.5 gradient L1), now on (real coarse frame + coarse velocity, nudged fine frame) crops. Weights: `weights/p2_h16x2_m0.nfw`, `p4_h16x2_m0.nfw`,
`p2_h16x2_m1.nfw`. Held-out validation loss (crop loss; the first number is the cubic baseline on the same crops):

| net | baseline | NET best | change |
|---|---|---|---|
| p2_h16x2_m0 (64->128, dens+vel nudge) | 0.03229 | 0.02458 | -23.9 % |
| p4_h16x2_m0 (32->128) | 0.05212 | 0.04099 | -21.4 % |
| p2_h16x2_m1 (64->128, velocity-only nudge) | 0.04281 | 0.03777 | -11.8 % |

Velocity adds 3 input channels to the first layer only (MAC/voxel in the Architecture section). The velocity-input GPU path is covered by the existing
parity test (r2 + vel + solid, rel diff 1.07e-6; all 9 lib + 5 GPU tests pass again after this round). Not re-run: GPU parity with the *new weight files* themselves (same shape as tested).

GPU timing of the round-2 nets (re-timed 2026-12-21 afternoon, `examples/bench_gpu`, same method as the round-1 table: median of 9 x 40
back-to-back submits then sync, wall clock, no timestamps). Three rounds, every net once per round in the order listed, median of the three
round values (range in brackets). The desktop held the GPU at 25-40 % utilisation at idle clocks before the runs (nvidia-smi; no `ollama` model
was loaded), so these are a little slow, as the round-1 table was:

| net | round | coarse -> fine | back-to-back | single submit+sync |
|---|---|---|---|---|
| `up2x` = `r2_h16x2` (byte-identical copy) | 1 | 64^3 -> 128^3 | 1.85 ms (1.82-1.95) | 1.84 ms |
| `p2_h16x2_m0` | 2 | 64^3 -> 128^3 | 2.02 ms (1.99-2.14) | 2.13 ms |
| `p2_h16x2_m1` | 2 (velocity-only nudge) | 64^3 -> 128^3 | 2.01 ms (1.96-2.13) | 1.97 ms |
| `r2_h8x2` | 1 (cheap 2x) | 64^3 -> 128^3 | 0.71 ms (0.70-0.74) | 0.71 ms |
| `up4x` = `r4_h16x2` (byte-identical copy) | 1 | 32^3 -> 128^3 | 0.91 ms (0.85-0.97) | 0.88 ms |
| `p4_h16x2_m0` | 2 | 32^3 -> 128^3 | 0.89 ms (0.89-0.90) | 0.93 ms |
| `r4_h8x2` | 1 (cheap 4x) | 32^3 -> 128^3 | 0.46 ms (0.45-0.47) | 0.50 ms |

The round-2 2x net costs about 9 % more than the round-1 2x net in the same rounds (its first layer reads 5 channels instead of 2); the round-2
4x net costs the same as the round-1 4x net. The round-1 nets measured 1.56-1.88 / 0.77-0.91 ms in the morning table above; this afternoon's
1.85 / 0.91 ms are at the top of those ranges.

Which file is loaded: none by default. `nf_solver::ScaledFluid::new` installs `TrilinearUpsampler`; the `Upsampler` trait
(`nf_solver/src/scaled.rs`) has no learned implementation anywhere (this crate's `Upscaler` does not implement it), and the engine plugin builds
neither `ScaledFluid` nor this crate. `up2x.nfw` / `up4x.nfw` are copies of the round-1 nets. The -12.5 % pooled figure is `p2_h16x2_m0`
(round 2); the round-1 net (`up2x.nfw`) gets -11.4 % on the same pairs.

## (1) Held-out nudged pairs (`out/nf_upres/eval2_*.md`, section A)

Mean over the held-out frames, NET vs cubic+conserve, L1 against the nudged fine frame (150 frames, 15 scenes). The pooled number is dominated by Rayleigh-Taylor and wind pillars:

| net | all | smoke | hot | vortex ring | wind pillars | R-T | gas pour | gradient L1 (cubic -> NET) |
|---|---|---|---|---|---|---|---|---|
| p2_h16x2_m0 | -12.5 % | -5.5 % | -0.8 % | -2.0 % | -69.1 % | +1.9 % | -14.7 % | 2.44e-2 -> 2.13e-2 |
| p4_h16x2_m0 | -12.8 % | -6.5 % | -3.8 % | -2.4 % | -24.0 % | -5.4 % | -7.8 % | 2.42e-2 -> 2.28e-2 |
| p2_h16x2_m1 (on m1 pairs) | -5.9 % | -0.4 % | -0.2 % | 0.0 % | -16.1 % | 0.0 % | -0.8 % | 2.69e-2 -> 2.58e-2 |
| round-1 `r2_h16x2` (no velocity, trained on box-filtered) on the same m0 pairs | -11.4 % | -3.3 % | -0.3 % | -0.6 % | -68.6 % | +2.7 % | -5.7 % | 2.44e-2 -> 2.16e-2 |

Reading: against a target that is *consistent* with the coarse input the gains are small outside wind pillars (-0.8 ... -6.5 % on the
plumes, vortex ring about -2 %, vs -20 ... -50 % on box-filtered input in round 1). Wind pillars' large gain is the learned prior for sharp slabs again
(the round-1 net, which never saw nudged data or velocity, gets the same -69 %). The new training helps the plumes a little over round 1 (smoke -5.5 vs -3.3 %,
gas pour -14.7 vs -5.7 %); R-T is +1.9 % (worse than cubic) at r = 2 and -5.4 % at r = 4 (single scene). Per-scene values range from +0.8 % (hot_plume_09, worse than cubic) to -18 %.

## (2) Real coarse free run vs INDEPENDENT fine free run (section B, final frame, 13 held-out scenes, 3 per family at most; R-T and gas pour have one)

Pointwise error is not meaningful here (the fine run diverges chaotically; pointwise L1 is within 1 % of cubic for the plumes). Distribution metrics, means over scenes (cubic -> NET; true in the last column):

| net | band energy above coarse Nyquist (fraction of true) | spectrum slope k=nc/4..64 | gradient-magnitude histogram distance to true (0 identical, 2 disjoint) |
|---|---|---|---|
| p2_h16x2_m0 | 0.635 -> 0.746 | -2.74 -> -2.63 (true -1.90) | 0.410 -> 0.282 |
| p4_h16x2_m0 (32 -> 128) | 0.619 -> 0.713 | -2.62 -> -2.83 (true -1.98) | 0.525 -> 0.491 |
| p2_h16x2_m1 (m1 mean over the same scenes) | 0.635 -> 0.723 | -2.74 -> -2.52 (true -1.90) | 0.410 -> 0.298 |
| round-1 `r2_h16x2` | 0.635 -> 0.767 | -2.74 -> -2.60 (true -1.90) | 0.410 -> 0.285 |

Per scene (p2_h16x2_m0): the means above are driven by wind pillars (band 0.66-0.76 -> 0.96-1.08, histogram distance 0.7-1.1 -> 0.2-0.4) and, less, gas pour and
smoke (band 0.51 -> 0.73 for smoke_plume_04); for the hot plumes, vortex rings and R-T the band moves by 0.0-0.04 and the histogram distance gets slightly *worse* (0.137 -> 0.144,
0.091 -> 0.107, 0.105 -> 0.138). Where the true spectrum is much shallower than any coarse-derived field (slopes -1.3 ... -1.5 in R-T, gas pour, smoke; the net stays at -2.4 ... -3.6) the net does
not restore it. The net is no better than the round-1 net on this test: the velocity channels and nudged training did not buy anything measurable here.

**Renders** (`out/nf_upres/eval2_<net>_<scene>.png`, columns: coarse 64^3 | cubic | NET | independent 128^3; same camera), judged by eye on smoke_plume_04, gas_pour_04 and wind_pillars_09 (p2_h16x2_m0):
cubic and NET are very hard to tell apart on the plume and the pour; the 128^3 run has finer curls and filaments that neither reconstructs (they are not in the coarse run: that
run developed different large-scale structure). On the wind pillars the NET has crisper slab edges, closer to the 128^3 image. No visible artefact, no visible added turbulence.

## (3) Temporal stability (section C; last 10 steps of the real coarse run, consecutive steps)

F(NET)/F(cubic) = mean frame-to-frame L1 change of the upscaled field relative to cubic's (which tracks the coarse change). Mean over 13 scenes:
p2_h16x2_m0 **1.039**, p4_h16x2_m0 1.046, p2_h16x2_m1 1.005, round-1 r2_h16x2 1.058 (range per scene 1.00-1.11). The net's added detail (NET minus cubic) changes by 0.26 (m0),
0.30 (r4), 0.16 (m1), 0.30 (round 1) of the cubic's own change per step. So the net adds ~4 % to the field's step-to-step change on top of the coarse motion; it shimmers somewhat
but not much more than the coarse field already moves, and less than the round-1 net. This is per-step (dt as in the scene); at a render rate of several frames per step the
relative flicker is the same ratio, and temporal smoothing of the detail layer would be needed only if 4 % is visible. No video was judged by eye.

## Verdict for real coarse input

Plainly: training on real coarse frames with nudged targets and velocity input gives **a modest measurable gain, not a decisive one**. On held-out nudged pairs the net is -2 ... -15 % L1 over cubic for
flows with free structure (smoke, hot plumes, vortex ring, gas pour) and ~-70 % on the sharp-slab wind scene; on the real-coarse-vs-independent-fine test the net moves the high-frequency band energy and
the gradient histogram a bit closer to the truth (mostly wind pillars) and leaves the spectral slope and the curl structure of the 128^3 run essentially where cubic is. It is better than round 1 on the nudged pairs for plumes
and gas, equal on the independent-run test, and its flicker is lower. It does not invent the missing turbulence, and the velocity channels did not show an effect beyond that. Rayleigh-Taylor remains the weakest pairing (nudge residual 5e-2).
The velocity-only nudge (m1) trains to a smaller gain, because its fine density is only loosely tied to the coarse one.

## Not verified / limitations (round 2)

- One nudge strength (alpha 0.5); no sweep, no check that more/less nudging changes the trained net.
- The fine run's detail under nudging was only looked at through its renders, not compared against an un-nudged run's statistics.
- Distribution metrics are on 1-3 scenes per family at one final frame; slopes from 16-64 shell fits of a non-stationary field.
- Net weights were trained once each (one seed); differences of 1-2 % between nets are within what a seed change may do (not measured).
- GPU timing of the round-2 nets was taken afterwards (table in "Nets" above: 2.02 ms 2x, 0.89 ms 4x); no GPU parity run with the new weight files; the repository CPU-only data tests were re-run (14 tests pass).
- Reproduce: `upres_gen_pairs out/upres_pairs all 10` (env `NUDGE_ALPHA=0.5`, feature `gen`), `upres_train_pairs --r 2 --mode 0 --hidden 16,16 --steps 6000 --out nf_upres/weights/p2_h16x2_m0.nfw`,
  `upres_eval_pairs nf_upres/weights/p2_h16x2_m0.nfw out/upres_pairs 0` (build with `--features gen`; all with `CARGO_TARGET_DIR=D:/cargo-target/nf-sim`).
