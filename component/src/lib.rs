//! Neural Fluids (`pulsar.neural_fluids`): the component crate.
//!
//! - [`FluidVolumeComponent`]: a box of fluid around its owner, shaped by a
//!   trained preset family, a `.vol` file or a simulation.
//! - Its source row ([`NeuralFluidsSourceRow`]), which SceneDB derives from the
//!   authored value and the plugin's row join places at the owner.
//! - The plugin's Helio feature ([`render_features`]) and scene rows
//!   ([`register_columns`], [`derivation`]).
//! - The migration of levels saved with neural fog ([`records`]).
//!
//! This crate registers nothing itself: the plugin's root crate
//! (`neural_fluids_plugin`) does.

#[cfg(feature = "gpu")]
mod rows;
#[cfg(feature = "gpu")]
pub use rows::*;

pub mod component;
pub mod records;
mod script;

pub use component::*;
