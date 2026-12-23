//! The fluid volume authoring: a box of density medium around its owner, its
//! density a preset family, a `.vol` file or a simulation.

#[cfg(feature = "gpu")]
mod shape;

use engine_class_derive::{engine_class, world_component};
use pulsar_reflection::Reflectable;
use serde::{Deserialize, Serialize};

/// Where a volume's density comes from.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, Reflectable)]
pub enum DensitySource {
    /// One of the families the network was trained on.
    #[default]
    Preset,
    /// A `.vol` file (`NVVOL001`) in the project.
    VolumeFile,
    /// Simulated: a gas (smoke, steam, a heavy vapour) on the fluid solver's
    /// grid: buoyant when lighter than the air, pressure-projected, carried
    /// around colliders flagged as fluid obstacles (physics), fed by its emitter.
    Simulated,
    /// A liquid: the solver's FLIP particles under gravity, incompressible,
    /// splashing against colliders flagged as fluid obstacles (physics) and the
    /// box's walls, drawn from their density.
    Liquid,
}

/// The density families: the first eight are the ones the network was trained on.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, Reflectable)]
pub enum DensityPreset {
    Plume,
    Shells,
    Nebula,
    Blocks,
    #[default]
    Clouds,
    Smoke,
    Sheets,
    Blobs,
    Cumulus,
    Stratus,
    Cirrus,
    Mist,
    Column,
    Ring,
}

#[engine_class(category = "Rendering", clone, debug, serialize, deserialize)]
#[category("Medium", category_color = "#D18F6F")]
#[category("Density", category_color = "#8F8FD1")]
#[category("Volume", category_color = "#8F8F8F")]
#[category("Simulation", category_color = "#6FA8D1")]
#[serde(default)]
pub struct FluidVolumeComponent {
    #[property(category = "Medium")]
    pub enabled: bool,
    /// Extinction per metre where the density is highest.
    #[property(min = 0.0, max = 50.0, step = 0.01, category = "Medium")]
    pub density: f32,
    /// Fraction of extinction that scatters, per colour channel.
    #[property(category = "Medium")]
    pub albedo: [f32; 3],
    /// Scene-linear radiance emitted per metre.
    #[property(category = "Medium")]
    pub emission: [f32; 3],
    #[property(min = -0.85, max = 0.85, step = 0.01, category = "Medium")]
    pub anisotropy: f32,
    /// Strength of the network's multiple scattering (1: as trained, 0: off).
    #[property(min = 0.0, max = 4.0, step = 0.05, category = "Medium")]
    pub multiple_scattering: f32,
    #[property(min = 0.0, max = 20.0, step = 0.05, category = "Medium")]
    pub light_intensity: f32,
    #[property(category = "Density")]
    pub density_source: DensitySource,
    #[property(category = "Density")]
    pub preset: DensityPreset,
    #[property(min = 0, max = 100000, category = "Density")]
    pub seed: i32,
    /// The `.vol` file, relative to the project.
    #[property(category = "Density")]
    pub volume_asset: String,
    /// Which volume of the file.
    #[property(min = 0, max = 255, category = "Density")]
    pub volume_index: i32,
    /// Full local extent in metres, before the owner's scale.
    #[property(category = "Volume")]
    pub size: [f32; 3],
    /// Fade toward the box's sides, as a fraction of its half extent.
    #[property(min = 0.0, max = 1.0, step = 0.01, category = "Volume")]
    pub edge_fade: f32,
    /// A simulated gas's density relative to the air around it: below 1 it
    /// rises, above 1 it sinks.
    #[property(min = 0.05, max = 4.0, step = 0.01, category = "Simulation")]
    pub gas_density: f32,
    /// A liquid's density in kilograms per cubic metre.
    #[property(min = 100.0, max = 3000.0, step = 10.0, category = "Simulation")]
    pub liquid_density: f32,
    /// Kinematic viscosity in square metres per second (0: inviscid).
    #[property(min = 0.0, max = 1.0, step = 0.001, category = "Simulation")]
    pub viscosity: f32,
    /// How fast a gas decays, per second (0: it lasts).
    #[property(min = 0.0, max = 5.0, step = 0.01, category = "Simulation")]
    pub dissipation: f32,
    /// A gas's vorticity confinement: puts back swirl the grid smooths away
    /// (0: off, the physical default).
    #[property(min = 0.0, max = 5.0, step = 0.05, category = "Simulation")]
    pub vorticity: f32,
    #[property(category = "Simulation")]
    pub emitter_enabled: bool,
    /// The emitter's centre in the box, each axis -1..1.
    #[property(category = "Simulation")]
    pub emitter_position: [f32; 3],
    /// The emitter's radius in metres.
    #[property(min = 0.01, max = 20.0, step = 0.01, category = "Simulation")]
    pub emitter_radius: f32,
    /// The emitter's velocity along the box's axes, metres per second (a
    /// liquid's stream flows along it).
    #[property(category = "Simulation")]
    pub emitter_velocity: [f32; 3],
    /// How fast a gas emitter fills its sphere, per second.
    #[property(min = 0.0, max = 100.0, step = 0.1, category = "Simulation")]
    pub emitter_rate: f32,
    /// The fraction of the box's height the medium fills at the start.
    #[property(min = 0.0, max = 1.0, step = 0.01, category = "Simulation")]
    pub initial_fill: f32,
    /// The box's top is open: a gas leaves through it, a liquid spills out.
    #[property(category = "Simulation")]
    pub open_top: bool,
}

impl Default for FluidVolumeComponent {
    fn default() -> Self {
        Self {
            enabled: true,
            density: 0.6,
            albedo: [0.9, 0.9, 0.9],
            emission: [0.0; 3],
            anisotropy: 0.4,
            multiple_scattering: 1.0,
            light_intensity: 1.0,
            density_source: DensitySource::Preset,
            preset: DensityPreset::Clouds,
            seed: 1,
            volume_asset: String::new(),
            volume_index: 0,
            size: [10.0, 6.0, 10.0],
            edge_fade: 0.1,
            gas_density: 0.6,
            liquid_density: 1000.0,
            viscosity: 0.0,
            dissipation: 0.0,
            vorticity: 0.0,
            emitter_enabled: true,
            emitter_position: [0.0, -0.7, 0.0],
            emitter_radius: 0.5,
            emitter_velocity: [0.0, 1.0, 0.0],
            emitter_rate: 10.0,
            initial_fill: 0.0,
            open_top: false,
        }

    }
}

#[world_component]
impl FluidVolumeComponent {}
