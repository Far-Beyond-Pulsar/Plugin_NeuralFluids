//! The fluid volume authoring: a box of density medium around its owner, its
//! density a preset family, a `.vol` file or a simulation.

use std::path::PathBuf;

use engine_class_derive::{engine_class, world_component};
use helio_pass_neural_fluids::presets::VolumeKind;
use engine_fs::virtual_fs;
use helio_pass_neural_fluids::shapes::{ShapeFiles, ShapeSource};
use helio_pass_neural_fluids::NeuralFluidsSimRow;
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

impl DensityPreset {
    fn kind(self) -> VolumeKind {
        match self {
            Self::Plume => VolumeKind::Plume,
            Self::Shells => VolumeKind::Shells,
            Self::Nebula => VolumeKind::Nebula,
            Self::Blocks => VolumeKind::Blocks,
            Self::Clouds => VolumeKind::Clouds,
            Self::Smoke => VolumeKind::Smoke,
            Self::Sheets => VolumeKind::Sheets,
            Self::Blobs => VolumeKind::Blobs,
            Self::Cumulus => VolumeKind::Cumulus,
            Self::Stratus => VolumeKind::Stratus,
            Self::Cirrus => VolumeKind::Cirrus,
            Self::Mist => VolumeKind::Mist,
            Self::Column => VolumeKind::Column,
            Self::Ring => VolumeKind::Ring,
        }
    }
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

impl FluidVolumeComponent {
    /// What a simulated or liquid volume simulates, as its row carries it
    /// (zero for the other sources).
    pub fn sim_row(&self) -> NeuralFluidsSimRow {
        let liquid = match self.density_source {
            DensitySource::Simulated => false,
            DensitySource::Liquid => true,
            DensitySource::Preset | DensitySource::VolumeFile => return NeuralFluidsSimRow::default(),
        };
        let density = if liquid { self.liquid_density.max(1.0) } else { self.gas_density.max(0.01) };
        let [x, y, z] = self.emitter_position.map(|v| v.clamp(-1.0, 1.0));
        let [vx, vy, vz] = self.emitter_velocity;
        NeuralFluidsSimRow {
            medium: [
                density,
                self.viscosity.max(0.0),
                self.dissipation.max(0.0),
                self.vorticity.max(0.0),
            ],
            emitter: [x, y, z, if self.emitter_enabled { self.emitter_radius.max(0.0) } else { 0.0 }],
            emitter_velocity: [vx, vy, vz, self.emitter_rate.max(0.0)],
            domain: [
                self.initial_fill.clamp(0.0, 1.0),
                if self.open_top { 1.0 } else { 0.0 },
                0.0,
                0.0,
            ],
        }
    }

    /// What makes this volume's density; `None` with no file chosen or a
    /// simulated or liquid volume (its density comes from the simulation).
    pub fn shape_source(&self) -> Option<ShapeSource> {
        match self.density_source {
            DensitySource::Preset => Some(ShapeSource::Preset {
                kind: self.preset.kind(),
                seed: self.seed.max(0) as u32,
            }),
            DensitySource::Simulated | DensitySource::Liquid => None,
            DensitySource::VolumeFile => {
                let file = self.volume_asset.trim();
                if file.is_empty() {
                    return None;
                }
                let path = PathBuf::from(file);
                let path = match engine_state::get_project_path() {
                    Some(root) if path.is_relative() => PathBuf::from(root).join(path),
                    _ => path,
                };
                Some(ShapeSource::File {
                    path,
                    index: self.volume_index.max(0) as u32,
                    files: PROJECT_FILES,
                })
            }
        }
    }
}

/// `.vol` files come through the engine's file layer, so those of a remote
/// project load too.
const PROJECT_FILES: ShapeFiles = ShapeFiles {
    read: |path| virtual_fs::read_file(path).map_err(|e| format!("{}: {e}", path.display())),
    modified: |path| {
        let meta = virtual_fs::metadata(path).ok()?;
        meta.modified_ns
            .or_else(|| meta.modified.map(|s| u128::from(s) * 1_000_000_000))
    },
};

#[world_component]
impl FluidVolumeComponent {}
