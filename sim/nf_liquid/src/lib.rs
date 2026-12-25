//! GPU FLIP/PIC liquid on the MAC grid of `nf_solver` (see `NOTES.md`, contract in `../DESIGN.md`).
pub mod config;
#[cfg(feature = "standalone")]
pub mod hero;
pub mod kernels;
pub mod quality;
#[cfg(feature = "standalone")]
pub mod scenes;
pub mod system;

pub use config::*;
pub use quality::*;
pub use system::*;
