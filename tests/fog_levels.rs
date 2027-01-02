//! A level saved with the neural fog plugin's volume loads with a fluid volume
//! in its place, as a game that links this plugin loads it.

use engine_backend::scene::{RuntimeLevel, SceneWorldExt};
use neural_fluids_plugin::neural_fluids_component::{DensityPreset, FluidVolumeComponent};
use pulsar_scene_model::attachments;

const LEVEL: &str = r#"{
    "version": "2.1",
    "objects": [{
        "id": "smoke", "name": "Smoke", "object_type": "Empty",
        "transform": {"position": [0.0, 1.0, 0.0], "rotation": [0.0, 0.0, 0.0], "scale": [1.0, 1.0, 1.0]},
        "parent": null, "visible": true, "locked": false, "props": {},
        "component_instances": [{
            "class_name": "NeuralFogVolumeComponent", "enabled": true,
            "data": {"density": 2.0, "preset": "Smoke", "size": [4.0, 5.0, 6.0]}
        }]
    }]
}"#;

#[test]
#[expect(clippy::disallowed_methods)] // A level file outside any project.
fn a_level_saved_with_neural_fog_loads_with_a_fluid_volume() {
    let path = std::env::temp_dir().join(format!("neural-fog-{}.level", std::process::id()));
    std::fs::write(&path, LEVEL).unwrap();
    let loaded = RuntimeLevel::load(&path);
    std::fs::remove_file(&path).unwrap();
    let scene = loaded.expect("the level loads").scene();
    let world = &scene.read().world;
    let owner = world.entity_for("smoke").expect("the object");
    let volumes: Vec<_> = attachments::instances(world, owner)
        .into_iter()
        .filter_map(|instance| world.get::<FluidVolumeComponent>(instance))
        .collect();
    assert_eq!(volumes.len(), 1);
    assert_eq!(volumes[0].density, 2.0);
    assert_eq!(volumes[0].preset, DensityPreset::Smoke);
    assert_eq!(volumes[0].size, [4.0, 5.0, 6.0]);
}
