//! Pure-CPU neural pressure projection: operator, CG reference, synthetic dataset, U-Net with
//! manual backprop, weight file. See `../DESIGN.md` for the contract and `RESULTS.md` for numbers.
pub mod case;
pub mod dataset;
pub mod dump;
pub mod eval;
pub mod net;
pub mod operator;
pub mod rng;

pub use case::{Case, AIR, FLUID, SOLID};
