//! The fluid volume authoring: a box of density medium around its owner, its
//! density a preset family, a `.vol` file or a simulation.

use std::path::PathBuf;

use engine_class_derive::{engine_class, world_component};
use helio_pass_neural_fluids::presets::VolumeKind;
use engine_fs::virtual_fs;
use helio_pass_neural_fluids::shapes::{ShapeFiles, ShapeSource};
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
    /// Simulated: a density grid that advects with the wind and turbulence
    /// and is displaced around colliders flagged `fog_obstacle` (physics).
    Simulated,
    /// A liquid: particles under gravity that push each other apart, splash
    /// against colliders flagged `fog_obstacle` (physics) and settle into a
    /// surface the march draws.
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
        }
    }
}

impl FluidVolumeComponent {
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
