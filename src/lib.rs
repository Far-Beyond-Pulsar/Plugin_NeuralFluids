//! Neural Fluids (`pulsar.neural_fluids`): the plugin's root crate, the one place the
//! plugin registers everything it contributes.
//!
//! - [`runtime`]: what a game links. The component class, its scene rows, the
//!   Helio feature and its settings.
//! - `editor` (with the `editor` feature): the environment mixer's entry.

pulsar_plugins::installed!("pulsar-plugin.toml", build);

/// Everything the plugin registers.
pub fn build(p: &mut pulsar_plugins::PluginBuilder) {
    #[cfg(feature = "editor")]
    p.add(pulsar_plugins::PluginIcon {
        origin: p.origin(),
        format: pulsar_plugins::IconFormat::Png,
        bytes: include_bytes!("../icon.png"),
    });
    runtime::build(p);
    #[cfg(feature = "editor")]
    editor::build(p);
}

pub use neural_fluids_component;
#[cfg(feature = "editor")]
pub use neural_fluids_editor;

#[cfg(feature = "gpu")]
mod rendering;
pub mod runtime;

#[cfg(feature = "editor")]
pub mod editor;

#[cfg(feature = "dll")]
plugin_editor_api::export_library_plugin!();
