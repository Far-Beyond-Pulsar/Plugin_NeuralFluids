//! The volumes' rendering half: their source rows, the join and the pass.

use super::*;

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
        },
    ))
}

pub fn render_features() -> helio_feature_api::FeatureSet {
    helio_feature_api::FeatureSet::new().with(helio_pass_neural_fluids::NeuralFluidsFeature)
}

// The join reads rows of these sizes.
const _: () = assert!(
    size_of::<NeuralFluidsSourceRow>() as u64
        == helio_pass_neural_fluids::scene_rows::VOLUME_SOURCE_ROW_BYTES
);

/// A simulated or liquid volume moves on the frame clock: with a still camera
/// and no edit, only an animated-content registration keeps a realtime
/// viewport drawing it. Shaped volumes (presets, meshes, files) hold still.
pub fn simulation_live(world: &pulsar_scenedb::World) -> bool {
    world
        .query::<&FluidVolumeComponent>()
        .any(|(instance, volume)| {
            volume.enabled
                && matches!(
                    volume.density_source,
                    DensitySource::Simulated | DensitySource::Liquid
                )
                && pulsar_scene_model::attachments::is_enabled(world, instance)
        })
}

/// The changes that can change [`simulation_live`]'s answer.
pub fn watch_simulation(world: &pulsar_scenedb::World) -> pulsar_scenedb::ChangeCursor {
    world.open_change_cursor::<FluidVolumeComponent>()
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

    #[test]
    fn only_an_enabled_simulated_or_liquid_volume_keeps_the_viewport_drawing() {
        let mut world = pulsar_scenedb::World::new();
        assert!(!simulation_live(&world));
        let (owner, entity) = (world.spawn(), world.spawn());
        world.insert(
            entity,
            pulsar_scene_model::attachments::ComponentOwner::new(owner, true),
        );
        for (source, enabled, live) in [
            (DensitySource::Preset, true, false),
            (DensitySource::VolumeFile, true, false),
            (DensitySource::Simulated, true, true),
            (DensitySource::Liquid, true, true),
            (DensitySource::Simulated, false, false),
        ] {
            let mut volume = FluidVolumeComponent::default();
            volume.density_source = source;
            volume.enabled = enabled;
            world.insert(entity, volume);
            assert_eq!(simulation_live(&world), live, "enabled {enabled}");
        }
        let mut volume = FluidVolumeComponent::default();
        volume.density_source = DensitySource::Liquid;
        world.insert(entity, volume);
        pulsar_scene_model::attachments::set_enabled(&mut world, entity, false);
        assert!(!simulation_live(&world), "a disabled instance holds still");
    }
}
