# Plugin_NeuralFluids

`pulsar.neural_fluids`: general-purpose fluids — density volumes (smoke,
simulated gases, liquids, and toward high-fi water and mixing) whose multiple
scattering comes from a small frozen network. Pulsar-Native keeps this plugin
at `plugins/vendor/neural_fluids`; it builds only inside a Pulsar-Native
checkout.

The simulations are the fluid solver in `sim/` (its own workspace for tests,
benches and the showcase): a `Simulated` volume runs `nf_solver`'s
`FluidSystem` (a gas on a MAC grid), a `Liquid` volume `nf_liquid`'s FLIP
`LiquidSystem`. `feature/src/sim.rs` owns them: one solver per simulated row
(at most `MAX_SIM_VOLUMES`), each step recorded into the frame's graphics stream
through `nf_core::Encoder` (no submit of its own, nothing waits on the GPU),
kernels compiled off the frame, the result resampled by one dispatch into the
row's band of the density texture the march reads. A volume's row marker
(`SIMULATED_SHAPE_KEY` / `LIQUID_SHAPE_KEY`) says which solver owns its band;
its `NeuralFluidsSimRow` carries the component's simulation authoring. The
README's "Engine integration" section has the design decisions (build, the
recording seam, lifetime, density band, compiles).

`nf_core`, `nf_solver` and `nf_liquid` are built into the engine without their
`standalone` feature: keep everything that waits on the GPU, needs a headless
device, writes files or needs `nf_neural` behind it. Their manifests do not
inherit from a workspace (the engine's workspace reads them too).

## Collision sources

Colliders reach the solvers only through the frame's contract `helio_frame_api::collision` (no physics or other
plugin's api crate): `scene_rows.rs` adds `collision::table(.., effects::FLUIDS, MAX_OBSTACLES)` to the plugin's row
join, which places the source rows flagged for fluids into `PlacedCollider` rows (`neural_fluids_obstacles`).
`shaders/neural_fluids_colliders.wgsl` gathers them, on the GPU, into each solver's `nf_solver::ColliderTable` (at most
`sim::SIM_COLLIDERS`, in row order); never read collider rows back. It includes the contract's snippet
(`//!use frame_collision`) and the solver's record (`//!use nf_solver_colliders`, `sim/nf_solver/shaders/colliders.wgsl`,
the one definition; the standalone `set_colliders` writes the same record), never a copy. Whoever writes the records also
writes the mask's indirect arguments (`coll_mask_groups`). Without a producer nothing is placed. The README's "Collision sources" section and Pulsar-Native's `.agents/COLLISION_SOURCES.md`
have the layout.

Before any change here, load the **`helio-architecture`** skill
(`crates/renderer/helio/.agents/skills/helio-architecture/SKILL.md` in a
Pulsar-Native checkout) and end with its report section.

```
# the engine's GPU tests load the profiler's and SceneDB's implementation libraries
cargo build --all-targets -p helio-pass-neural-fluids -p neural_fluids_component -p neural_fluids_plugin -p profiling_impl -p scenedb_impl --features scenedb_impl/gpu,scenedb_impl/telemetry
cargo test -p helio-pass-neural-fluids -p neural_fluids_component -p neural_fluids_plugin -p profiling_impl -p scenedb_impl --features scenedb_impl/gpu,scenedb_impl/telemetry
# the solver's own suites
cd sim && CARGO_TARGET_DIR=<target>/nf-sim cargo test --workspace --release
```
