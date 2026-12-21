//! Neural Fluids (`pulsar.neural_fluids`): the component crate.
//!
//! - [`FluidVolumeComponent`]: a box of fluid around its owner, shaped by a
//!   trained preset family, a `.vol` file or a simulation.
//! - Its source row ([`NeuralFluidsSourceRow`]), which SceneDB derives from the
//!   authored value and the plugin's row join places at the owner.
//! - The plugin's Helio feature ([`render_features`]) and scene rows
//!   ([`register_columns`], [`derivation`]).
//!
//! This crate registers nothing itself: the plugin's root crate
//! (`neural_fluids_plugin`) does.

pub mod component;

pub use component::*;

use pulsar_scenedb::gpu::{GpuMirrorHandle, SceneGpuStore};
use pulsar_scenedb_derive::SceneStore;

/// Where the volumes' source rows live.
pub const NEURAL_FLUIDS_SOURCES_BUFFER: &str = "neural_fluids_sources";

/// A volume's source row: its local size (`xyz`, full extent before the
/// owner's scale), then the pass row with its matrix and half extents left to
/// the join.
#[derive(SceneStore, bytemuck::Pod, bytemuck::Zeroable, Clone, Copy, Debug, PartialEq)]
#[repr(C)]
#[gpu(layout = packed, buffer = "neural_fluids_sources")]
pub struct NeuralFluidsSourceRow {
    #[gpu]
    pub size: [f32; 4],
    #[gpu]
    pub inv: [f32; 12],
    #[gpu]
    pub enabled: u32,
    #[gpu]
    pub shape_key: u32,
    #[gpu]
    pub density: f32,
    #[gpu]
    pub anisotropy: f32,
    #[gpu]
    pub albedo: [f32; 4],
    #[gpu]
    pub emission: [f32; 4],
    #[gpu]
    pub extent: [f32; 4],
    /// The simulation's authoring (`NeuralFluidsSimRow`, four vec4s).
    #[gpu]
    pub sim: [f32; 16],
}

impl NeuralFluidsSourceRow {
    /// The row of `fog`, registering its density shape.
    pub fn of(fog: &FluidVolumeComponent) -> Self {
        let simulated = fog.density_source == DensitySource::Simulated;
        let liquid = fog.density_source == DensitySource::Liquid;
        let shape_key = if simulated {
            // The simulation's marker, not an atlas shape.
            helio_pass_neural_fluids::SIMULATED_SHAPE_KEY
        } else if liquid {
            // The liquid solver's marker, not an atlas shape.
            helio_pass_neural_fluids::LIQUID_SHAPE_KEY
        } else {
            fog.shape_source()
                .map(helio_pass_neural_fluids::shapes::register)
                .unwrap_or(0)
        };
        Self {
            size: [fog.size[0], fog.size[1], fog.size[2], 0.0],
            inv: [0.0; 12],
            // A volume with no shape holds no medium (a simulated or liquid
            // one always has its simulation).
            enabled: u32::from(fog.enabled && (simulated || liquid || shape_key != 0)),
            shape_key,
            density: fog.density.max(0.0),
            anisotropy: fog.anisotropy.clamp(-0.85, 0.85),
            albedo: [
                fog.albedo[0],
                fog.albedo[1],
                fog.albedo[2],
                fog.multiple_scattering.max(0.0),
            ],
            emission: [
                fog.emission[0],
                fog.emission[1],
                fog.emission[2],
                fog.edge_fade.clamp(0.0, 1.0),
            ],
            extent: [0.0, 0.0, 0.0, fog.light_intensity.max(0.0)],
            sim: bytemuck::cast(fog.sim_row()),
        }
    }
}

fn dispatch(mirror: &GpuMirrorHandle, row: u32, data: *const (), is_new_insert: bool) {
    // SAFETY: SceneDB reaches this only through the authored component's own
    // `ComponentId`, with a pointer to a live value.
    let authored = unsafe { &*(data as *const FluidVolumeComponent) };
    pulsar_scenedb::gpu::write_derived_row(
        mirror,
        row,
        &NeuralFluidsSourceRow::of(authored),
        is_new_insert,
    );
}

fn clear(mirror: &GpuMirrorHandle, row: u32) {
    pulsar_scenedb::gpu::clear_derived_row::<NeuralFluidsSourceRow>(mirror, row);
}

pulsar_scenedb::pulsar_reflection::inventory::submit! {
    pulsar_scenedb::gpu::GpuMirrorRegistration {
        component_id: pulsar_scenedb::component_id::<FluidVolumeComponent>,
        dispatch,
    }
}

pulsar_scenedb::pulsar_reflection::inventory::submit! {
    pulsar_scenedb::gpu::GpuClearRegistration {
        component_id: pulsar_scenedb::component_id::<FluidVolumeComponent>,
        clear,
    }
}

/// Registers the source rows' SceneDB columns the row join reads.
pub fn register_columns(store: &mut SceneGpuStore, device: &std::sync::Arc<wgpu::Device>) {
    NeuralFluidsSourceRow::register_gpu_columns_growable(store, 16, device);
}

/// The plugin's row join over the engine's rows.
pub fn derivation(
    device: &wgpu::Device,
    keys: helio_scene_join::RowJoinKeys,
) -> Box<dyn helio_scene_join::SceneDerivation> {
    let key = helio_scene_join::BufferKey::of;
    Box::new(helio_pass_neural_fluids::scene_rows::scene_rows(
        device,
        keys,
        helio_pass_neural_fluids::scene_rows::NeuralFluidsRowSources {
            volumes: key(NEURAL_FLUIDS_SOURCES_BUFFER),
            obstacles: key(helio_neural_fog_api::NEURAL_FOG_OBSTACLE_SOURCES_BUFFER),
        },
    ))
}

pub fn render_features() -> helio_feature_api::FeatureSet {
    helio_feature_api::FeatureSet::new().with(helio_pass_neural_fluids::NeuralFluidsFeature)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_source_row_is_what_the_join_reads() {
        assert_eq!(
            std::mem::size_of::<NeuralFluidsSourceRow>() as u64,
            helio_pass_neural_fluids::scene_rows::VOLUME_SOURCE_ROW_BYTES
        );
    }

    #[test]
    fn a_disabled_volume_or_a_missing_file_derives_an_inert_row() {
        let mut fog = FluidVolumeComponent::default();
        assert_eq!(NeuralFluidsSourceRow::of(&fog).enabled, 1);
        fog.enabled = false;
        assert_eq!(NeuralFluidsSourceRow::of(&fog).enabled, 0);
        fog.enabled = true;
        fog.density_source = DensitySource::VolumeFile;
        assert_eq!(NeuralFluidsSourceRow::of(&fog).enabled, 0);
    }

    #[test]
    fn a_simulated_volume_derives_an_enabled_row_with_the_marker_key() {
        let mut fog = FluidVolumeComponent::default();
        fog.density_source = DensitySource::Simulated;
        let row = NeuralFluidsSourceRow::of(&fog);
        assert_eq!(row.enabled, 1);
        assert_eq!(row.shape_key, helio_pass_neural_fluids::SIMULATED_SHAPE_KEY);
    }

    #[test]
    fn a_simulated_volume_carries_its_authoring_and_others_carry_none() {
        let mut fog = FluidVolumeComponent::default();
        assert_eq!(NeuralFluidsSourceRow::of(&fog).sim, [0.0; 16]);
        fog.density_source = DensitySource::Simulated;
        fog.gas_density = 0.4;
        fog.initial_fill = 0.25;
        fog.emitter_enabled = false;
        let sim: helio_pass_neural_fluids::NeuralFluidsSimRow =
            bytemuck::cast(NeuralFluidsSourceRow::of(&fog).sim);
        assert_eq!(sim.medium[0], 0.4);
        assert_eq!(sim.emitter[3], 0.0, "a disabled emitter has no radius");
        assert_eq!(sim.domain[0], 0.25);
        fog.density_source = DensitySource::Liquid;
        let sim: helio_pass_neural_fluids::NeuralFluidsSimRow =
            bytemuck::cast(NeuralFluidsSourceRow::of(&fog).sim);
        assert_eq!(sim.medium[0], 1000.0, "a liquid's density is its own");
    }

    #[test]
    fn a_liquid_volume_derives_an_enabled_row_with_the_liquid_marker() {

        let mut fog = FluidVolumeComponent::default();
        fog.density_source = DensitySource::Liquid;
        let row = NeuralFluidsSourceRow::of(&fog);
        assert_eq!(row.enabled, 1);
        assert_eq!(row.shape_key, helio_pass_neural_fluids::LIQUID_SHAPE_KEY);
        fog.enabled = false;
        assert_eq!(NeuralFluidsSourceRow::of(&fog).enabled, 0);
    }
}
