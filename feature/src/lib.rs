//! Neural fluids: bounded volumes of fluid (gas, smoke, liquid) whose multiple scattering is predicted
//! by a small frozen network (`neural-volumetric-renderer`).
//!
//! - [`NeuralFluidsVolumeRow`]: the row the march reads (this crate owns its
//!   layout; the component crate asserts its source row matches).
//! - [`NeuralFluidsPass`]: resolve, march (reduced resolution), temporal,
//!   composite (`color * transmittance + scatter`).
//! - [`shapes`]: the density shapes (procedural presets and `.vol` files),
//!   made on a worker and kept in one 3D atlas of the shapes in use.
//! - [`weights`]: the network, with the CPU evaluation the shader mirrors.

pub mod feature;
mod pass;
pub mod presets;
mod rng;
pub mod sim;
pub mod scene_rows;
pub mod settings;
pub mod shapes;
pub mod volume;
pub mod weights;

pub use feature::NeuralFluidsFeature;
pub use pass::{NeuralFluidsPass, DEBUG_VIEWS, DEBUG_VIEW_FIRST};
pub use settings::{NeuralFluidsSettings, NEURAL_FLUIDS};

/// Graph key of the scene colour with neural fluids composited.
pub const NEURAL_FLUIDS_HDR: &str = "neural_fluids_hdr";
/// The volume rows' buffer ([`NeuralFluidsVolumeRow`], [`MAX_VOLUMES`]).
pub const NEURAL_FLUIDS_VOLUMES: &str = "neural_fluids_volumes";

/// Graph key of the placed obstacle rows.
pub const NEURAL_FLUIDS_OBSTACLES: &str = "neural_fluids_obstacles";

/// The shape key a simulated (gas) volume's row carries: its density is the
/// fluid solver's ([`sim`]) band of the density texture, not the atlas
/// (`shaders/neural_fluids_march.wgsl` declares the same; a test reads it).
pub const SIMULATED_SHAPE_KEY: u32 = 0xffff_fffe;
/// The shape key a liquid volume's row carries: its density is the liquid
/// solver's ([`sim`]) band, read like a simulated one's.
pub const LIQUID_SHAPE_KEY: u32 = 0xffff_fffd;

// The shader's bounds (`shaders/neural_fluids_march.wgsl` declares the same; a
// test reads them from the source).
pub const MAX_VOLUMES: u32 = 64;
/// Obstacle rows the join places (placed colliders beyond these are not
/// walls to the simulations; each solver takes at most 16 of them, those that
/// reach its box).
pub const MAX_OBSTACLES: u32 = 64;
/// Simulation bands: simulated volumes beyond these hold no medium. A volume's
/// band is its row's index.
pub const MAX_SIM_VOLUMES: u32 = 8;
pub const MAX_PIXEL_VOLUMES: u32 = 4;
pub const MAX_VOLUME_LIGHTS: u32 = 4;
/// Distinct density shapes resident at once.
pub const MAX_SHAPES: u32 = 8;
pub const MAX_STEPS: u32 = 128;
pub const MAX_LIGHT_SCAN: u32 = 256;
/// Voxels along one side of a density shape, the resolution the network was
/// trained at (its probe mips cover the same physical scales).
pub const SHAPE_SIDE: u32 = 128;

/// One neural fluids volume (44 words): the frame-to-box transform (the frame's
/// space into `[-1, 1]^3`), its medium, then what a simulated or liquid
/// volume simulates ([`NeuralFluidsSimRow`], zero for the others).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct NeuralFluidsVolumeRow {
    /// Three rows of a 3x4 affine matrix, translation in `w`.
    pub inv: [[f32; 4]; 3],
    pub enabled: u32,
    /// The density shape ([`shapes::ShapeSource::key`]).
    pub shape_key: u32,
    /// Extinction per metre where the shape is densest.
    pub density: f32,
    pub anisotropy: f32,
    /// rgb albedo, w the multiple scattering's strength (1: as trained).
    pub albedo: [f32; 4],
    /// rgb emission per metre, w the edge fade (fraction of the half extent).
    pub emission: [f32; 4],
    /// Half extents in metres, w the light intensity multiplier.
    pub extent: [f32; 4],
    /// The simulation's authoring (read on the CPU by [`sim`]; the march
    /// skips it).
    pub sim: NeuralFluidsSimRow,
}

/// What a simulated or liquid volume simulates (16 words), from its component.
/// Positions are in the volume's own `[-1, 1]^3`, directions along its own
/// axes, sizes in metres.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct NeuralFluidsSimRow {
    /// x the medium's density (a gas: relative to the ambient air, below 1
    /// rises; a liquid: kg per cubic metre), y its kinematic viscosity (m^2/s),
    /// z its decay per second (a gas), w the vorticity confinement (a gas, 0: off).
    pub medium: [f32; 4],
    /// xyz the emitter's centre, w its radius in metres (0: no emitter).
    pub emitter: [f32; 4],
    /// xyz the emitter's velocity in metres per second, w its rate (a gas: how
    /// fast it fills its sphere, per second; a liquid: unused, the stream's
    /// flux follows its speed).
    pub emitter_velocity: [f32; 4],
    /// x the fraction of the box's height filled at the start, y 1 when the
    /// box's top is open (gas leaves, liquid spills), zw zero.
    pub domain: [f32; 4],
}

impl Default for NeuralFluidsVolumeRow {
    fn default() -> Self {
        Self {
            inv: [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
            ],
            enabled: 1,
            shape_key: 0,
            density: 0.6,
            anisotropy: 0.4,
            albedo: [0.9, 0.9, 0.9, 1.0],
            emission: [0.0; 4],
            extent: [1.0, 1.0, 1.0, 1.0],
            sim: NeuralFluidsSimRow::default(),
        }
    }
}

// SAFETY: `#[repr(C)]` bytemuck `Pod` row with no padding.
unsafe impl pulsar_scenedb::Pod for NeuralFluidsVolumeRow {}

/// The buffer the march reads [`NeuralFluidsVolumeRow`]s from.
pub const NEURAL_FLUIDS_VOLUME_ROWS: helio_core::BufferContract<NeuralFluidsVolumeRow> =
    helio_core::BufferContract::new(NEURAL_FLUIDS_VOLUMES);

/// One placed obstacle (20 words): the frame-to-shape-local transform, then
/// what the shape is and how its push fades. The row join writes it from a
/// collider's source row ([`helio_neural_fog_api`]) at its owner's transform;
/// `shaders/rows_neural_fluids_obstacle.wgsl` and the simulation read this layout.
/// Every field is a scalar or a `vec4`: the shader's struct must land on the
/// same offsets (a `vec3` would align to 16 here and not in WGSL).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct NeuralFluidsObstacleRow {
    /// Three rows of a 3x4 affine matrix taking a point of the frame into
    /// the shape's local space (its origin at the shape's centre).
    pub inv: [[f32; 4]; 3],
    /// The [`helio_neural_fog_api::shape`] kind.
    pub kind: u32,
    /// A box's half extents (`xyz`); otherwise radius, full length along the
    /// axis and the axis (0 X, 1 Y, 2 Z).
    pub dims: [f32; 3],
    /// How far past the shape's bounds the push fades out, in metres.
    pub softness: f32,
    /// How strongly the collider pushes the fluid it moves through.
    pub strength: f32,
    /// Padding (zero).
    pub _pad: [u32; 2],
}

// SAFETY: `#[repr(C)]` bytemuck `Pod` row with no padding holes beyond `_pad`.
unsafe impl pulsar_scenedb::Pod for NeuralFluidsObstacleRow {}

/// The buffer the simulation reads [`NeuralFluidsObstacleRow`]s from.
pub const NEURAL_FLUIDS_OBSTACLE_ROWS: helio_core::BufferContract<NeuralFluidsObstacleRow> =
    helio_core::BufferContract::new(NEURAL_FLUIDS_OBSTACLES);

#[cfg(test)]
pub(crate) const MARCH_SHADER: &str = include_str!("../shaders/neural_fluids_march.wgsl");
#[cfg(test)]
pub(crate) const MLP_SHADER: &str = include_str!("../shaders/neural_fluids_mlp.wgsl");

/// The network's shader, included by the march.
pub const MLP_SNIPPET: helio_core::shader::ShaderSnippet =
    helio_core::wgsl_snippet!("//!use neural_fluids_mlp", "../shaders/neural_fluids_mlp.wgsl");

/// The volume row's layout, included by both the march and the simulation.
pub const VOLUME_ROW_SNIPPET: helio_core::shader::ShaderSnippet =
    helio_core::wgsl_snippet!("//!use neural_fluids_volume_row", "../shaders/neural_fluids_volume_row.wgsl");

#[cfg(test)]
mod tests;
