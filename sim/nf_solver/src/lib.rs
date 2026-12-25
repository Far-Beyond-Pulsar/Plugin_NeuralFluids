//! GPU MAC-grid fluid solver (see `../DESIGN.md`, `NOTES.md`).
//!
//! Without the `standalone` feature (an engine's build) the crate is the solver alone: `FluidSystem`,
//! `Projection`, the settings and the rate decoupling, each step recorded through `nf_core::Encoder` into the
//! host's command stream. The learned projection, demonstration scenes, dumps, timing and blocking readbacks
//! come with `standalone`.
pub mod blend;
#[cfg(feature = "standalone")]
pub mod casedump;
pub mod colliders;
pub mod domain;
pub mod fluid;
#[cfg(feature = "standalone")]
pub mod imgdump;
pub mod kernels;
pub mod mac;
#[cfg(feature = "standalone")]
pub mod neural;
pub mod projection;
pub mod quality;
#[cfg(feature = "standalone")]
pub mod scaled;
#[cfg(feature = "standalone")]
pub mod scenes;
pub use blend::*;
pub use colliders::*;
pub use domain::*;
pub use fluid::*;
pub use mac::*;
pub use projection::*;
pub use quality::*;
#[cfg(feature = "standalone")]
pub use scaled::*;
