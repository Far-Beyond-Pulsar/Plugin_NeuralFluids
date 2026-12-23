//! What the neural fluids plugin registers for the editor.

use neural_fluids_editor::{labels, level_editor};
use ui_level_editor::extend::{CreateEntry, EnvironmentListing};

pub(crate) fn build(p: &mut pulsar_plugins::PluginBuilder) {
    p.add(CreateEntry {
        origin: p.origin(),
        id: "environment_fluid_volume",
        menu_label: None,
        environment_label: Some(labels::fluid_volume),
        quick_add: None,
        offered: None,
        order: 450,
        create: level_editor::add_fluid_volume,
    });

    p.add(EnvironmentListing {
        origin: p.origin(),
        class_name: "FluidVolumeComponent",
        label: labels::fluid_volume,
        order: 50,
        create_entry: Some("environment_fluid_volume"),
    });
}
