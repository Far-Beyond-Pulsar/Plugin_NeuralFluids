//! Neural Fluids (`pulsar.neural_fluids`): the editor crate. It registers nothing
//! itself: the plugin's root crate submits [`level_editor`]'s entry. The
//! inspector edits the component through its reflected properties.

pub mod level_editor;
