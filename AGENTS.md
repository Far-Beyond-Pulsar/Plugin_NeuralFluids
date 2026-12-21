# Plugin_NeuralFluids

`pulsar.neural_fluids`: general-purpose fluids — density volumes (fog, smoke,
simulated media, liquids, and toward high-fi water and mixing) whose multiple
scattering comes from a small frozen network. Pulsar-Native keeps this plugin
at `plugins/vendor/neural_fluids`; it builds only inside a Pulsar-Native
checkout.

The plugin carries two simulations, both writing the march's density texture:
the advection grid (`feature/shaders/neural_fluids_sim.wgsl`: wind, curl-noise
turbulence, inflow, dissipation, hard walls) and the particle liquid
(`feature/src/liquid.rs` with `feature/shaders/neural_fluids_liquid.wgsl`:
position-based fluids — gravity, a bounded neighbour grid, density-constraint
passes, XSPH viscosity, a fixed-point splat). A volume's row marker
(`SIMULATED_SHAPE_KEY` / `LIQUID_SHAPE_KEY`) says which owns its band; the
march reads either band the same way.

Before any change here, load the **`helio-architecture`** skill
(`crates/renderer/helio/.agents/skills/helio-architecture/SKILL.md` in a
Pulsar-Native checkout) and end with its report section.

```
cargo test -p helio-pass-neural-fluids -p neural_fluids_component -p neural_fluids_plugin
```
