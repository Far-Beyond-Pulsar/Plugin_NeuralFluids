//! Neural fluids in the level editor's environment mixer.

use neural_fluids_component::FluidVolumeComponent;
use ui_level_editor::LevelEditorState;
use ui_level_editor::commands::{CommandResult, TypedComponent};
use ui_level_editor::extend::add_object;
use ui_level_editor::scene_edit::{ObjectType, Transform};

/// A default neural fluids volume, as one undoable command.
pub fn add_fluid_volume(state: &mut LevelEditorState) -> CommandResult {
    add_object(
        state,
        "Fluid Volume",
        ObjectType::Empty,
        Transform::default(),
        vec![TypedComponent::new(FluidVolumeComponent::default())],
    )
}
