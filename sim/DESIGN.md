# Neural fluid solver: design contract

Standalone workspace (`sim/`), headless wgpu 30, no engine dependency. Build with
`CARGO_TARGET_DIR=D:/cargo-target/nf-sim cargo <cmd> -p <crate> --release`. One shared target
directory; never create another. No Python, no ML runtime: everything is Rust + WGSL.

Goal: real-time (AAA budget: whole fluid step <= ~4 ms at 128^3 on a 4090, <= 1 ms of it the pressure
projection) simulation of generic fluids (gas, smoke, mixtures of different densities, free-surface
liquids with different viscosities and densities), and their rendering. The "neural" parts are
(1) a learned pressure projection (U-Net predicting the pressure of the variable-density Poisson
problem, polished by a few smoothing sweeps), (2) the already-shipped learned multiple-scattering
network used by the volume renderer. Everything must be honest: every claim in docs comes from a
test or a measurement; baselines are real (Jacobi, red-black Gauss-Seidel, multigrid V-cycle, CG on
the CPU as ground truth).

Naming rules: never name any commercial engine or middleware product in code, docs or commit text.

## Crates

| crate | owner | what |
|---|---|---|
| `nf_core` | done | `Gpu` (headless device, storage buffer, upload, read, sync) |
| `nf_neural` | agent A | pure CPU: Poisson operator, CG reference, dataset generation, U-Net forward + manual backprop + Adam, training binary, weight file format. No wgpu. |
| `nf_solver` | agent B | GPU MAC-grid solver: advection, forces, colliders, projection (Jacobi / RBGS / multigrid / neural), gas + mixing scenes |
| `nf_render` | agent C | headless GPU renderer: volume march (with the learned scattering MLP), liquid iso-surface, colliders, ground, sky; PNG/GIF writers |
| `nf_liquid` | agent D (later) | FLIP particles on top of `nf_solver` |
| `nf_report` | last | charts (SVG + PNG), GIF assembly, README assets |

## Conventions (all crates)

* Grid `[nx, ny, nz]`, cell size `dx` metres, cell index `i = x + nx*(y + ny*z)`. World position of
  cell centre `(x+0.5, y+0.5, z+0.5)*dx`. Y is up. Gravity default `(0,-9.81,0)`.
* Velocity is MAC-staggered, three f32 storage buffers: `u` of size `(nx+1)*ny*nz` (face `x` is the
  face on the low-x side of cell `x`), `v` of `nx*(ny+1)*nz`, `w` of `nx*ny*(nz+1)`. Same index
  scheme with the face counts as strides.
* Cell label buffer, `u32` per cell: `0` AIR (Dirichlet `q = 0`, free surface or open boundary),
  `1` FLUID (unknown), `2` SOLID (no unknown, never flows).
* Face coefficient buffers `bx, by, bz` (same sizes as `u, v, w`), f32 `beta = rho_ref / rho_face`
  where flow is allowed, exactly `0` on a face that is a wall (touches a SOLID cell, or is on a closed
  domain border). `rho_ref` is the ambient density (1.0 for a single fluid). Faces between a FLUID
  and an AIR cell carry beta of the fluid side.

## The projection problem (the one contract every piece shares)

Unknown `q` (FLUID cells), `q = 0` in AIR cells. With `q = dt/dx * p` (so `q` has units of velocity),
the projected velocity is `u_f' = u_f + beta_f * (q_hi - q_lo)` (sign corrected in round 2: with `A q = D` the minus sign leaves the divergence doubled) for every face with `beta_f > 0`;
faces with `beta_f == 0` keep their (obstacle) velocity. Incompressibility `sum_faces sign*u' = 0`
(sign `+1` on the high face, `-1` on the low face) gives, per FLUID cell `c`:

```
(A q)_c = sum over its 6 faces f with beta_f>0 of beta_f * (q_c - q_nb(f))   [q_nb = 0 for AIR, SOLID never appears]
D_c     = sum over its 6 faces of sign_f * u_f                                [wall faces included, obstacle velocity]
A q = D
```

`A` is symmetric positive (semi)definite (an M-matrix). A pure-Neumann domain (no AIR cell) is singular:
subtract the mean of `D` and the mean of `q` (compatibility). Everything is in grid units, so a solution
scales as `q ~ D / beta`. The neural net works on normalised inputs: `D / max|D|`, `beta / max(beta)`,
and its output is rescaled by `max|D| / max(beta)`.

`Projection` API (in `nf_solver`, `nf_liquid` builds on it, do not change the shapes without telling
the owner of the other side):

```rust
pub enum ProjectionKind { Jacobi{iters:u32}, Rbgs{iters:u32}, Multigrid{vcycles:u32, pre:u32, post:u32},
                          Neural{polish_sweeps:u32}, Exact /* GPU CG to 1e-6, for tests */ }
pub struct MacBuffers { pub dims:[u32;3], pub u,v,w,bx,by,bz: wgpu::Buffer, pub label: wgpu::Buffer,
                        pub q: wgpu::Buffer /* warm start in, solution out */ , ...scratch }
impl Projection { pub fn new(gpu:&Arc<Gpu>, dims:[u32;3], kind:ProjectionKind)->Self;
                  pub fn set_kind(&mut self, k:ProjectionKind);
                  pub fn encode(&mut self, enc:&mut wgpu::CommandEncoder, g:&MacBuffers); // divergence, solve, gradient subtract
                  pub fn residual(&self, g:&MacBuffers) -> ProjectionStats /* max|D|, max|Aq-D|, max|div after| (blocking, for tests) */ }
```

## Projection case dump (training data from real solver states)

Binary little endian: magic `NFPC`, u32 version 1, u32 nx, ny, nz, then arrays in this order:
`label[n] u32`, `bx[(nx+1)ny nz]`, `by`, `bz` f32, `D[n]` f32, `q_prev[n]` f32, `q_ref[n]` f32
(q_ref may be all NaN when unknown). `nf_neural::dump::read_case` reads it, the solver writes it.

## Neural projection network (`nf_neural`)

Fully convolutional 3D U-Net, 4 levels (dims must be divisible by 8; the solver pads), 3x3x3 convs,
LeakyReLU(0.01), average-pool down, trilinear (or nearest, the trainer decides and documents) up with
skip concat. Per-cell input channels (10): normalised `D`, normalised `q_prev` (warm start),
`beta` of the 6 faces of the cell (normalised), `is_air`, `is_fluid`. Output 1 channel `q_hat`,
multiplied by the fluid mask. Channel widths are a config (target: 4-8 at full res, up to 16-24 at the
coarse levels); the budget is the GPU inference time at 128^3 (target < 1.5 ms). Weights file
`.nfw`: magic `NFW1`, config (levels, widths, up mode), then f32 tensors in layer order; a CPU
`forward()` is the reference the GPU kernel is tested against (max abs diff < 1e-4 relative).

### Correction net (round 2, `NFW2`; the 10-channel net above is unchanged and stays `NFW1`)

For warm-started real states the net predicts a *correction*. Differences from the 10-channel contract:

* **11 input channels**: the 10 above plus channel 10 = `r = D - A q_prev` (per cell, fluid only, same normalisation).
* **Normalisation scale** `s = max |r|` over fluid cells (1 if zero) instead of `max |D|`; `D_n = D/s`, `q_prev_n = q_prev * bmax/s`, `r_n = r/s`, `beta_n = beta/bmax`. The net output is in the same normalised units, physical `dq = out * s/bmax`.
* **Delta output**: `q_hat = q_prev + out`, multiplied by the fluid mask (flag bit0 of the `NFW2` header). A zero last layer returns exactly the warm start.
* **Architecture options** carried in the header: per-level conv kernel size (1 or 3; the cheap nets use a 1x1 first/last conv at level 0), and learned 2x2x2 stride-2 down-convs (+LeakyReLU, weights `[cout][cin][dz][dy][dx]`) instead of average pooling (flag bit1; the down conv is the first encoder conv of its level).
* `NFW2` header: `NFW2`, levels, widths[], enc_convs[], dec_convs[], in_ch, up_mode, flags (bit0 delta, bit1 down_conv), ks[levels], layer count, per layer (cin, cout, k) with k = 2 meaning the stride-2 conv, then weights and biases. `NFW1` files keep loading.
Losses: supervised `|q_hat - q_cg|` (CG ground truth to 1e-5 on the CPU), plus the residual
`|A q_hat - D|` (physics term), plus the post-polish residual. Training data: synthetic (random
smooth/turbulent `D`, random solids, random density blobs and layered interfaces with density ratios up
to 1:1000 in the *face coefficient*, random free surfaces) then fine-tuning on solver dumps.
Report: residual reduction factor and divergence after projection vs. Jacobi / RBGS / V-cycle at
equal sweep count and at equal GPU time (the solver owner measures GPU time).

## Solver (`nf_solver`)

* Fluid description: up to 4 species, each `{density, viscosity, extinction, albedo/colour, dissipation}`
  plus the ambient gas. Per cell species volume fractions `c_k`; `rho = rho_bg(1-sum c) + sum c_k rho_k`;
  so heavy/light mixtures separate by themselves (the variable-density projection handles buoyancy:
  uniform gravity acts on the velocity, `beta=rho_ref/rho` in the projection).
* Step: colliders -> labels + solid face velocities; advect velocity and species (MacCormack with a
  min/max limiter, CFL sub-steps); body forces (gravity, vorticity confinement, emitters); viscosity
  (implicit Jacobi iterations when `nu` is large); `Projection`; clamp.
* Colliders: analytic SDF sphere / box / capsule, static or moving (linear and angular velocity), rasterised each step
  through a per-tile mask of the colliders near it (`ColliderTable`; a host may write its records on the GPU).
  Boundaries: closed or open per side.
* Optional separate `.scene` helpers in `nf_solver::scenes`: smoke plume, hot plume, two-fluid
  Rayleigh-Taylor, dam-like gas release, flow through obstacles.
* Tests (real assertions): divergence after projection below tolerance for each kind; Exact vs CPU
  CG; mass (species total) conservation within tolerance in a closed box; hydrostatic rest (heavy
  fluid at the bottom of a closed box stays at rest, `|u| < eps`); Rayleigh-Taylor growth rate vs.
  the linear-theory value within a stated tolerance; flow around a sphere is divergence free and
  the velocity into the sphere is zero; determinism.

## Liquid (`nf_liquid`)

FLIP/PIC hybrid on the same MAC grid: particle -> grid with fixed-point atomics, gravity, colliders,
`Projection` with AIR labels as the free surface, grid -> particle (FLIP/PIC blend), velocity
extrapolation into air, particle advection with collider SDF collision, density-correction push to
prevent volume loss/clumping, emitters (pooled particles). Per-particle species id: viscosity and
density per species (density enters beta through the splatted cell density, so two liquids of
different density form layers). Tests: volume (particle count x particle volume) drift, hydrostatic
pool at rest, dam break front position vs. the Ritter / shallow-water front speed (`2 sqrt(g h)`), no
particle leaves the colliders, determinism of counts.

## Renderer (`nf_render`)

Headless compute rendering to an RGBA f32 buffer (read back, tonemapped to PNG, many frames to GIF).
Scene = camera, one sun + sky gradient, ground plane, analytic colliders, then either a volume
(density grids per species -> ray march, single light with shadow march, scattering through the
shipped network in `../feature/assets/weights.bin`, `../feature/shaders/neural_fluids_mlp.wgsl`, the
feature definition in `../feature/shaders/neural_fluids_march.wgsl`) or liquid (particles splatted to
a smooth scalar field, iso-surface march, normals from the gradient, Fresnel, one refraction/
reflection bounce, Beer-Lambert absorption, droplets). Test: image statistics, analytic cases (a
sphere of constant density: transmittance matches `exp(-sigma*chord)` within 1%), CPU/GPU parity of
the MLP, no NaNs.

## Working rules for agents

* Edit only your own crate. Build and test only your own crate (`-p`). Do not run workspace-wide
  builds. The GPU is shared: do not publish timing numbers measured while other agents work; the
  final benchmark runs alone.
* Never commit, push, or touch files outside `plugins/vendor/neural_fluids/sim/` (and your docs).
* Every module gets tests that assert numbers. Visual checks: write PNGs into
  `sim/out/<crate>/` and look at them (the Read tool shows images). `sim/out/` is gitignored scratch.
* Report at the end: what is built, what each test proves, measured numbers (marked with the
  conditions), what is NOT done or not verified. No claim without a test or measurement behind it.
