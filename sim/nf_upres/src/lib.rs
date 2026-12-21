//! `nf_upres`: opt-in neural detail upscaler for the fluid density field (2x / 4x), CPU reference + trainer + GPU kernel.
//! See `../RESULTS.md`.
pub mod data;
pub mod model;
pub mod resample;
pub mod gpu;
pub use gpu::Upscaler;
#[cfg(feature = "gen")]
pub mod scenegen;
#[cfg(feature = "gen")]
pub mod nudge;
pub mod metrics;
pub mod train;
