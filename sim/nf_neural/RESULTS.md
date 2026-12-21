# nf_neural results

Everything below comes from runs on this machine (CPU only, 16 cores shared with other work). Reproduce:
`CARGO_TARGET_DIR=D:/cargo-target/nf-sim cargo run -p nf_neural --release --bin train -- --steps 6000 --out out/nf_neural/run1`
(the large net: `--steps 8000 --widths 8,16,24,32,48 --enc 2,2,2,1,1 --dec 2,2,1,1,1`). Evaluate saved weights with
`--eval-only weights/pressure.nfw`. Tests: `cargo test -p nf_neural --release` (19 pass).

## What is built

`operator` (conductance-form operator, red-black GS with exact adjoint, weighted Jacobi, aggregation multigrid V-cycle,
f64 preconditioned CG with Jacobi / multigrid preconditioners, per-component nullspace removal), `dataset`
(deterministic generator, 16/32/64^3), `dump` (NFPC read/write), `net` (U-Net, tape-based manual backprop, Adam,
`.nfw`), `eval` (loss with differentiable polish, held-out table), `bin/train`.

CG ground truth: f64 CG on the f32 operator, MG preconditioner, 9-19 iterations at 32^3 for 1e-6; the reported true
residual of the f32-rounded solution is 1e-6..1e-5 (f32 storage floor on 1000:1 cases), which is why the dataset test
uses 1e-5.

## Architecture (`weights/pressure.nfw`, the 1 ms-class budget net)

4 levels, widths 4/8/16/24, one 3x3x3 conv + LeakyReLU(0.01) per encoder level, average-pool down, nearest-neighbour
up (decision: no extra kernel; the conv after the concat smooths), skip concat, one conv per decoder level, final 1x1
conv (zero-initialised, output times the fluid mask). 10 input channels per DESIGN.md. **39 613 parameters, 3 480
MAC per full-resolution cell** (`macs_per_cell`, counts every layer at its resolution). At 128^3 that is 7.3 GMAC
(~14.6 GFLOP) per inference. I did not measure GPU time; whether that fits 1 ms is **unverified** (it needs ~15 TFLOP/s
effective, optimistic for small-channel 3D convs; expect it to be memory/launch bound — the solver owner must measure).
CPU training cost: ~0.13 s per step for batch 16 at 32^3.

`weights/pressure_large.nfw`: widths 8/16/24/32/48 (5 levels, 2 convs on the top three encoder levels, 2 on the two
finest decoder levels), 239 185 params, **16 286 MAC/cell (4.7x the budget net; far over the 1 ms target)**, 0.96 MB.
It is a capacity probe, not a candidate for the 1 ms budget.

## Training

Synthetic cases generated fresh per chunk (384 cases reused for 48 steps), 32^3, batch 16, Adam, cosine lr 2e-3 -> 2e-5,
100 warm-up steps, grad-norm clip 10. Loss per case (all in normalised units, norms not squares):
`|P q_hat - q_cg|/|q_cg| + |A q_hat - D|/|D| + |A S(q_hat) - D|/|D|`, `S` = 2 red-black GS sweeps, differentiated
exactly (gradient checks pass: net 637 params worst 7e-4 relative; full loss median 4e-4, p90 2e-3).
Training curve of the budget net (batch-mean loss / sup / residual / post-polish residual): step 20: 2.93/1.00/1.00/0.93;
500: 1.92/0.75/0.67/0.49; 1000: 1.67/0.65/0.61/0.40; 2000: 1.45/0.57/0.55/0.33; 4000: 1.32/0.51/0.52/0.29;
6000: 1.27/0.49/0.50/0.28. Held-out median residual of net+2 RBGS: 0.480 (step 250), 0.335 (1000), 0.248 (2000),
0.193 (4000), 0.189 (5000, best, exported), 0.193 (6000): converged at this capacity. Wall time 830 s.

Variants tried (same eval set, net+2 RBGS median residual at the end): 5 levels + residual input channel
`D - A q_prev` (11 channels): 0.1815 (6000 steps); 5 levels without it was killed at 4750 steps at 0.177 (a process
kill, not a failure; not repeated). The residual channel and the 5th level are therefore worth ~0.01 here, within
what I would call noise between runs (I did not repeat seeds). The large net: 0.1175 at 7750 steps (see below).

## Held-out tables, budget net (`pressure.nfw`)

Baselines start from the same warm start `q_prev` the net sees (half the cases have q_prev = 0, the rest a noisy
scaled previous solution; noisy warm starts can have a residual far above 1, which is why the *means* of the plain
sweeps are huge; read the medians). Residual = |A q - D|/|D|; q error is against the CG solution (nullspace removed).

**held-out 32^3 (training distribution)** (160 cases; residual = |A q - D|/|D|, q error = |q - q_cg|/|q_cg|)

| method | residual mean | residual median | q error mean | q error median |
|---|---|---|---|---|
| zero guess (q=0) | 1.000e0 | 1.000e0 | 1.000e0 | 1.000e0 |
| warm start q_prev | 2.001e1 | 1.000e0 | 9.338e-1 | 1.000e0 |
| net only | 4.907e-1 | 4.043e-1 | 4.934e-1 | 4.069e-1 |
| net + 1 RBGS | 3.816e-1 | 2.728e-1 | 4.637e-1 | 3.939e-1 |
| net + 2 RBGS | 2.800e-1 | 1.887e-1 | 4.355e-1 | 3.802e-1 |
| net + 4 RBGS | 2.093e-1 | 1.349e-1 | 3.963e-1 | 3.568e-1 |
| Jacobi x2 | 9.578e0 | 7.837e-1 | 8.594e-1 | 9.440e-1 |
| Jacobi x4 | 6.198e0 | 6.726e-1 | 8.108e-1 | 8.953e-1 |
| Jacobi x8 | 3.596e0 | 5.445e-1 | 7.414e-1 | 8.207e-1 |
| Jacobi x16 | 2.022e0 | 3.993e-1 | 6.491e-1 | 7.096e-1 |
| RBGS x1 | 1.581e1 | 1.164e0 | 8.756e-1 | 9.570e-1 |
| RBGS x2 | 9.637e0 | 9.858e-1 | 8.221e-1 | 9.063e-1 |
| RBGS x4 | 5.335e0 | 7.904e-1 | 7.490e-1 | 8.319e-1 |
| RBGS x8 | 2.904e0 | 5.768e-1 | 6.539e-1 | 7.160e-1 |
| RBGS x16 | 1.584e0 | 3.664e-1 | 5.395e-1 | 5.609e-1 |
| RBGS x32 | 7.554e-1 | 2.030e-1 | 4.149e-1 | 4.084e-1 |
| MG-PCG x1 (1 V-cycle, 2+2 Jacobi) | 1.288e1 | 8.930e-1 | 2.440e-1 | 1.911e-1 |
| MG-PCG x2 | 9.238e0 | 3.701e-1 | 1.177e-1 | 7.985e-2 |
| MG-PCG x4 | 4.851e0 | 3.956e-2 | 3.568e-2 | 9.645e-3 |

net+2 RBGS has a smaller residual than: RBGS x16 in 80% of cases, RBGS x8 in 91%, MG-PCG x1 in 100%.

**held-out 64^3 (net trained at 32^3)** (16 cases; residual = |A q - D|/|D|, q error = |q - q_cg|/|q_cg|)

| method | residual mean | residual median | q error mean | q error median |
|---|---|---|---|---|
| zero guess (q=0) | 1.000e0 | 1.000e0 | 1.000e0 | 1.000e0 |
| warm start q_prev | 1.793e1 | 1.000e0 | 9.976e-1 | 1.000e0 |
| net only | 4.813e-1 | 3.727e-1 | 5.701e-1 | 4.876e-1 |
| net + 1 RBGS | 4.077e-1 | 2.700e-1 | 5.664e-1 | 4.868e-1 |
| net + 2 RBGS | 3.194e-1 | 2.092e-1 | 5.621e-1 | 4.858e-1 |
| net + 4 RBGS | 2.580e-1 | 1.688e-1 | 5.545e-1 | 4.840e-1 |
| Jacobi x2 | 1.015e1 | 8.296e-1 | 9.712e-1 | 9.901e-1 |
| Jacobi x4 | 8.094e0 | 7.143e-1 | 9.495e-1 | 9.807e-1 |
| Jacobi x8 | 6.413e0 | 5.959e-1 | 9.128e-1 | 9.629e-1 |
| Jacobi x16 | 4.608e0 | 4.727e-1 | 8.548e-1 | 9.305e-1 |
| RBGS x1 | 1.599e1 | 1.212e0 | 9.773e-1 | 9.926e-1 |
| RBGS x2 | 1.198e1 | 1.037e0 | 9.548e-1 | 9.830e-1 |
| RBGS x4 | 9.295e0 | 8.750e-1 | 9.171e-1 | 9.660e-1 |
| RBGS x8 | 6.642e0 | 6.768e-1 | 8.580e-1 | 9.324e-1 |
| RBGS x16 | 3.942e0 | 5.141e-1 | 7.750e-1 | 8.763e-1 |
| RBGS x32 | 2.012e0 | 3.692e-1 | 6.706e-1 | 7.670e-1 |
| MG-PCG x1 (1 V-cycle, 2+2 Jacobi) | 9.082e0 | 1.259e0 | 2.219e-1 | 2.353e-1 |
| MG-PCG x2 | 2.354e0 | 7.045e-1 | 9.559e-2 | 1.001e-1 |
| MG-PCG x4 | 2.194e-1 | 9.371e-2 | 1.659e-2 | 1.425e-2 |

net+2 RBGS has a smaller residual than: RBGS x16 in 94% of cases, RBGS x8 in 94%, MG-PCG x1 in 100%.

**held-out 32^3, density ratio fixed at 1000:1** (100 cases; residual = |A q - D|/|D|, q error = |q - q_cg|/|q_cg|)

| method | residual mean | residual median | q error mean | q error median |
|---|---|---|---|---|
| zero guess (q=0) | 1.000e0 | 1.000e0 | 1.000e0 | 1.000e0 |
| warm start q_prev | 1.106e2 | 1.006e0 | 9.210e-1 | 1.000e0 |
| net only | 6.837e-1 | 6.302e-1 | 8.224e-1 | 9.837e-1 |
| net + 1 RBGS | 5.903e-1 | 5.920e-1 | 7.413e-1 | 8.855e-1 |
| net + 2 RBGS | 4.578e-1 | 4.398e-1 | 6.649e-1 | 7.720e-1 |
| net + 4 RBGS | 3.570e-1 | 3.335e-1 | 5.632e-1 | 6.323e-1 |
| Jacobi x2 | 4.791e1 | 8.035e-1 | 8.164e-1 | 8.700e-1 |
| Jacobi x4 | 3.118e1 | 7.166e-1 | 7.492e-1 | 7.747e-1 |
| Jacobi x8 | 1.899e1 | 6.091e-1 | 6.567e-1 | 6.565e-1 |
| Jacobi x16 | 1.103e1 | 4.712e-1 | 5.412e-1 | 5.248e-1 |
| RBGS x1 | 7.991e1 | 1.178e0 | 8.392e-1 | 8.961e-1 |
| RBGS x2 | 4.826e1 | 1.042e0 | 7.649e-1 | 7.974e-1 |
| RBGS x4 | 2.809e1 | 8.781e-1 | 6.667e-1 | 6.723e-1 |
| RBGS x8 | 1.591e1 | 6.763e-1 | 5.471e-1 | 5.278e-1 |
| RBGS x16 | 8.486e0 | 5.275e-1 | 4.141e-1 | 3.535e-1 |
| RBGS x32 | 4.066e0 | 3.423e-1 | 2.852e-1 | 2.070e-1 |
| MG-PCG x1 (1 V-cycle, 2+2 Jacobi) | 5.017e1 | 4.238e0 | 3.180e-1 | 2.000e-1 |
| MG-PCG x2 | 3.200e1 | 2.249e0 | 1.707e-1 | 8.853e-2 |
| MG-PCG x4 | 1.382e1 | 3.731e-1 | 6.830e-2 | 1.208e-2 |

net+2 RBGS has a smaller residual than: RBGS x16 in 63% of cases, RBGS x8 in 80%, MG-PCG x1 in 100%.

## Held-out, large net (`pressure_large.nfw`, 16 286 MAC/cell), net rows only

| set | net only (mean/median res) | net + 2 RBGS | net + 4 RBGS | wins vs RBGS x16 |
|---|---|---|---|---|
| 32^3 (160) | 3.57e-1 / 2.57e-1 | 1.99e-1 / 1.17e-1 | 1.51e-1 / 8.3e-2 | 91% |
| 64^3 (16) | 3.70e-1 / 3.28e-1 | 2.60e-1 / 1.67e-1 | 2.13e-1 / 1.32e-1 | 94% |
| 32^3, 1000:1 (100) | 5.80e-1 / 5.06e-1 | 3.84e-1 / 3.13e-1 | 2.99e-1 / 2.24e-1 | 73% |

(Baseline rows are identical to the tables above: same sets.)

## Reading the numbers honestly

* Goal "after 2 polish sweeps beat 16 plain RBGS sweeps on held-out cases": **met on the median** for both nets
  (budget net 0.189 vs 0.366 at 32^3; wins in 80% of cases; 94% at 64^3; only 63% at 1000:1 where the margin is
  0.44 vs 0.53). By mean it is also better, but the means of the baselines are dominated by bad warm starts.
* The net alone is weak: residual 0.40 median (budget net). It removes the smooth part of the error and
  leaves the rest to the polish. It is not a solver; q error after net+2 RBGS is still 0.38 median (32^3).
* **A multigrid-preconditioned CG baseline is much stronger**: 4 MG-PCG iterations reach residual 0.04 / q error 0.01
  at 32^3 (median), far below anything the nets reach, and 2 iterations (0.37 residual, q error 0.08) already match the
  net's residual with a much better q error. Cost in sweep-equivalents is *not* equal (a V-cycle is ~6-7 fine
  sweeps plus dot-product reductions, which are expensive on a GPU; the net is 3 480 MAC/cell): the equal-GPU-time
  comparison has to be measured by the solver owner. I make no claim that the net beats multigrid.
* Single MG-PCG iteration with warm start is poor in the median at 1000:1 (residual 4.2 > 1): one preconditioned
  step from a noisy warm start can increase the 2-norm residual while decreasing the A-norm error.
* Generalisation: trained at 32^3 only; at 64^3 the relative gain is as good or better (fully convolutional; the
  baselines are worse at 64^3). 1000:1 is where it is weakest (residual 0.44 after polish); the training mix draws the
  ratio log-uniformly in [1, 1000] so the extreme end is rare.
* Failure modes seen: mean residuals of all methods are dominated by a few cases with a bad warm start / strong
  contrast; the net's q error stays high (0.4-0.5) because a 4-level receptive field cannot carry the global
  low-frequency part of a Poisson solution; capacity (4.7x MAC) helped the median 0.19 -> 0.12, extra depth and the
  residual channel barely; the loss weights (1,1,1) were not tuned; one seed per config; no dump fine-tuning (no solver dumps exist).
* Timings: no GPU number exists. The MAC counts above are the only cost figures.

## Contract notes found while building (DESIGN.md)

1. **Sign.** With `A q = D` and `(Aq)_c = sum beta (q_c - q_nb)` the divergence-free update is
   `u' = u + beta (q_hi - q_lo)`, not `u - beta (q_hi - q_lo)`; with the written sign the divergence doubles
   (test `projected_velocity_is_divergence_free` asserts both: relative divergence after ~1e-6 with `+`, and `-` leaves
   it >= 0.5x the original). Either flip the update or solve `A q = -D`. I kept `A q = D` (the operator definition other
   crates use) and the net is sign-agnostic (it learns whatever `D` convention it is trained with: the dump `q_ref`
   must follow the same convention as the solver's update).
2. **Open borders.** A border face with `beta > 0` is treated as a face to an AIR cell (`q = 0` outside); DESIGN.md
   does not say it. Faces without a FLUID neighbour are set to `beta = 0` by the generator and sanitised in the net
   features.
3. **Singular domains** may have several floating components; the operator removes the mean per component, and `D`
   is made compatible per component (generator subtracts the component mean from `D`; with obstacle velocities this
   makes `D` no longer exactly the flux sum of the stored velocities, tests use `obstacle_velocity = false` for the
   divergence check).
4. Dims must be divisible by `2^(levels-1)`: 8 for 4 levels (as written), 16 for the 5-level variant.
5. The `beta/max(beta)` normalisation makes small betas (1:1000) tiny net inputs; I kept the contract (no log
   transform); a transform may help the 1000:1 case (not tried).

---

# Round 2: a correction net for real solver states

Question: can a net trained for the real distribution (dumps in `sim/out/dumps`, warm-started, density ratio <= ~3)
beat multigrid at equal time? **Answer from the accuracy numbers below: not the cheap nets; the 3 588 MAC net
(about the cost of the 1 ms net) only matches one solver-grade V(2,2) in accuracy at a similar cost. I did not
find a net that wins, and stopped there.** GPU time was not measured by me; the closed-loop comparison is the solver
owner's.

## What changed in the code

* `train` binary: `--dumps sim/out/dumps` switches to real mode (`src/bin/train/real.rs`); the binary is now named
  **`nfn_train`** (another crate's `train` binary landed in the same `train.exe` in the shared target directory, and
  `cargo run --bin train` ran the wrong program once; use `cargo run -p nf_neural --release --bin nfn_train -- ...`).
* Data: dumps by scene. **Held out entirely: `liquid/water_honey_pour` (30 states, the third liquid scene) and
  `gas/vortex_ring` (44 states).** From the other 15 scenes every 10th state (index 5) is a validation set (32 states,
  used to pick the checkpoint, so it is slightly optimistic and neighbouring states are correlated); the rest (about
  290) train. Each training sample is a dump with probability 0.7, else a fresh synthetic case (32^3, density ratio <= 10^0.5,
  mostly good warm starts: alpha 0.6-1.1, noise <= 0.3, 10% zero).
* Net: 11 inputs (adds `D - A q_prev`), problem scale `max|D - A q_prev|`, delta output `q_hat = q_prev + net`,
  1x1 convs at level 0 and learned 2x2x2 stride-2 down-convs for the cheap nets. Header `NFW2` carries channel count,
  kernel sizes, flags (DESIGN.md, "Correction net"). The GPU kernel needs: in_ch 11, the `max|r|` reduction in place of
  `max|D|`, the delta add, k=1 convs, stride-2 conv. Parameter layout `[cout][cin][kz][ky][kx]`, stride-2 `[cout][cin][dz][dy][dx]`.
* Loss (per case, delta mode): `0.3 ln(|q_hat - q_ref|/|q_ref - q_prev| + 1e-3) + 0.3 ln(|A q_hat - D|/|D| + 1e-4) +
  1.0 ln(|A S(q_hat) - D|/|D| + 1e-4)`, `S` = 1 red-black GS sweep, exactly differentiated (new gradient tests with
  delta, down-conv, 1x1 and the log loss pass: median relative error 1e-3). The log makes a 2x better case count the same
  at 1e-1 and at 1e-3.
* Metrics now also report `max|div|/max|D|`; for a fluid cell the divergence after projection equals `D - A q`, so this is
  `max|D - A q| / max|D|`.
* Tests: 21 pass (`nfw2_round_trip_delta_downconv` checks the header, 470 MAC and that a zero last layer returns the warm start).

## Nets (`weights/pressure_real_*.nfw`; batch 8; 7, 14 and 13 minutes of CPU training)

| file | levels / widths | kernels | MAC/cell | params | steps |
|---|---|---|---|---|---|
| `pressure_real_tiny470.nfw` | 4: 4/6/8/12, stride-2 down-convs | 1x1 at level 0, 3x3x3 above | **470** | 8 069 | 3 000 |
| `pressure_real_825.nfw` | 4: 4/8/12/16, stride-2 down-convs | 1x1 at level 0 | **825** | 16 113 | 6 000 |
| `pressure_real_3588.nfw` | 4: 4/8/16/24, avg-pool | 3x3x3 everywhere | **3 588** | 39 721 | 6 000 |

## Held-out tables (median over states of relative residual |D - A q|/|D| / max|D - A q|/max|D|)

Baselines start from the same warm start. "RBGS xk" = k red-black sweeps, "MG-PCG x1" = one MG-preconditioned CG
iteration (one aggregation V(2,2) cycle), "V(2,2) x1" = one stationary V(2,2) cycle of my CPU multigrid. **My CPU
V-cycle uses piecewise-constant prolongation and is much weaker than the solver's multigrid**: the solver's 1xV(2,2)
reaches about 1.6e-2 median relative residual on dumped gas and 2xV(2,2) 1.6e-2 on dumped liquids
(`nf_solver/NEURAL_RESULTS.md`, same dumps, GPU kernels), against 6.7e-2 / 1.1e-1 for my 1xV(2,2) here. Use the solver's
numbers as the multigrid reference; mine as "a one-cycle multigrid of lesser quality".

Held-out gas `vortex_ring` (44 states, 32x48x32 and 64^3):

| method | residual / max div |
|---|---|
| warm start (zero update) | 9.5e-2 / 8.9e-2 |
| tiny470 net / +1 RBGS / +2 RBGS | 1.5e-1 / 1.1e-1; 6.1e-2 / 6.6e-2; 3.2e-2 / 3.2e-2 |
| 825 net / +1 / +2 | 1.4e-1 / 1.1e-1; 6.4e-2 / 6.8e-2; 3.4e-2 / 4.0e-2 |
| 3588 net / +1 / +2 / +4 | 2.2e-2 / 2.2e-2; 1.9e-2 / 2.0e-2; 1.6e-2 / 1.6e-2; 1.2e-2 / 1.1e-2 |
| RBGS x2 / x4 / x8 / x16 | 9.4e-2 / 1.0e-1; 6.8e-2 / 6.7e-2; 4.3e-2 / 3.8e-2; 2.2e-2 / 1.5e-2 |
| my CPU V(2,2) x1 / MG-PCG x1 / x2 / x4 | 6.7e-2 / 4.6e-2; 6.6e-2 / 4.4e-2; 1.2e-2 / 9.5e-3; 1.0e-3 / 8.2e-4 |

Held-out liquid `water_honey_pour` (30 states, 80x56x40; the warm start is useless, residual 1.06):

| method | residual / max div |
|---|---|
| warm start | 1.06 / 1.6 |
| tiny470 net / +1 / +2 | 6.6e-1 / 6.4e-1; 1.7e-1 / 2.8e-1; 9.1e-2 / 1.3e-1 |
| 825 net / +1 / +2 | 7.2e-1 / 5.8e-1; 1.7e-1 / 2.2e-1; 8.3e-2 / 1.1e-1 |
| 3588 net / +1 / +2 / +4 | 2.7e-1 / 4.5e-1; 7.9e-2 / 1.4e-1; 4.4e-2 / 8.1e-2; 2.8e-2 / 4.4e-2 |
| RBGS x2 / x4 / x8 / x16 | 1.7e-1 / 2.1e-1; 8.4e-2 / 9.9e-2; 3.9e-2 / 4.1e-2; 1.5e-2 / 1.6e-2 |
| my CPU V(2,2) x1 / MG-PCG x1 / x2 / x4 | 1.1e-1 / 1.0e-1; 1.2e-1 / 1.2e-1; 2.9e-2 / 3.5e-2; 2.9e-3 / 2.7e-3 |

Validation states from the training scenes (32): warm 2.9e-1 / 3.3e-1; tiny470 net+1 7.2e-2 / 1.0e-1, +2 4.7e-2 / 5.8e-2;
3588 net 9.6e-2 / 1.0e-1, +1 3.3e-2 / 5.3e-2, +2 2.0e-2 / 2.5e-2; RBGS x8 2.2e-2 / 1.9e-2, x16 9.6e-3 / 7.3e-3; V(2,2) x1
7.9e-2 / 5.8e-2; MG-PCG x2 3.6e-2 / 2.8e-2. Full tables with means and q errors:
`sim/out/nf_neural/real_a_470`, `real_b_825`, `sim/out/nfn_runs/c_3588` (`final_report.md`; `sim/out` is scratch).

## Reading it

* **No cheap net helps.** The 470 and 825 MAC nets do *worse than the warm start on gas on their own* (1.5e-1 vs 9.5e-2 on
  the vortex ring), and net + 1 RBGS (6e-2) is about what 4-5 plain RBGS sweeps give (6.8e-2 at x4, 4.3e-2 at x8).
  The net replaces about 3-5 sweeps of accuracy; a tiny net costs at least as much GPU time as that many sweeps
  (a sweep is a single stencil pass; my estimate from the solver's RBGS timings is about 0.05 ms at 128^3, the tiny net
  is unmeasured, plausibly 0.15-0.3 ms): **no gain expected, unmeasured.** Going from 470 to 825 MAC changed nothing
  (net+1 on validation 7.2e-2 vs 7.0e-2): at these sizes the limit is the missing 3x3x3 convolution at full resolution,
  not width.
* **The 3x3x3-at-level-0 net (3 588 MAC, ~1 ms class) is the first that is useful on its own** (vortex ring 2.2e-2
  alone, 1.6e-2 with 2 sweeps; honey 2.7e-1 alone, 4.4e-2 with 2 sweeps), which is the accuracy of the solver's
  1xV(2,2) on gas (1.6e-2) at about the same GPU cost (the 10-channel 3 480 MAC net measured 0.99 ms; this one has 3 588 MAC and an extra input channel, not measured; MG 1xV(2,2) 0.94 ms at 128^3 in
  NEURAL_RESULTS). It does not beat it at equal time, and on liquids it is behind (4.4e-2 after 2 sweeps vs 1.6e-2 for
  the solver's 2xV(2,2)); 16 plain RBGS sweeps reach 1.5e-2 there. Two more V-cycles take multigrid to 1e-3 where the nets
  have no equivalent step: a net cannot be iterated to convergence the way MG-PCG can.
* The q error of every net stays at 2e-2 to 1e-1: it corrects the residual, not the pressure itself.
* **Conclusion: on real states multigrid still wins accuracy per millisecond or ties; I stop here as asked.** What I did not
  try: a net on top of the *solver's* multigrid (net as a smoother / coarse-grid correction instead of a replacement),
  f16 inference, training on more dump scenes (only 17 scenes exist), more than one seed, longer training (the 3588 net was
  still improving slowly at 6000 steps: validation net+1 5.8e-2 at 1000 steps, 4.1e-2 at 2500, 3.3e-2 at 4500), loss
  weights, validation-based selection leakage (small).
* Collision found on the way: the training logs `out/real_a2.log`, `out/real_c.log` and the file `out/nf_neural/real_c_3588`
  were overwritten by another agent's run of the same name, which killed one of my runs; reruns use `sim/out/nfn_runs/`.
