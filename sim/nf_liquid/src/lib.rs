//! GPU FLIP/PIC liquid on the MAC grid of `nf_solver` (see `NOTES.md`, contract in `../DESIGN.md`).
pub mod config;
pub mod quality;
pub mod kernels;
#[cfg(feature = "standalone")]
pub mod scenes;
#[cfg(feature = "standalone")]
pub mod hero;
pub mod system;

pub use config::*;
pub use quality::*;
pub use system::*;
