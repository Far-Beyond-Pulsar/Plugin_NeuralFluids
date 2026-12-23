//! Neural Fluids (`pulsar.neural_fluids`): the editor crate. It registers nothing
//! itself: the plugin's root crate submits [`level_editor`]'s entry. The
//! inspector edits the component through its reflected properties.

// The level editor UI's text (`locales/`).
rust_i18n::i18n!("locales", fallback = "en");

/// The names the level editor shows for this plugin's entries.
pub mod labels;
pub mod level_editor;
