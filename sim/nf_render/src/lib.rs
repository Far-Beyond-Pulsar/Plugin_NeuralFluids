//! Headless GPU renderer for the neural fluid solver: a ray-marched density volume with the
//! shipped learned multiple-scattering network, a particle or level-set liquid drawn as an
//! iso-surface (Fresnel, one refraction bounce, absorption), analytic colliders, a ground
//! plane and a sky, all in compute shaders writing an RGBA f32 buffer. See `NOTES.md`.

mod mlp;
mod output;
pub mod procedural;
mod renderer;

pub use mlp::{MlpWeights, MLP_INPUTS, SHIPPED_WEIGHTS};
pub use output::{aces, display_byte, downscale, save_png, srgb_encode, to_image, tonemap_rgba8, GifWriter};
pub use renderer::{mlp_eval_gpu, Renderer};


/// Pinhole camera. `fov_y` is the full vertical field of view in radians.
#[derive(Clone, Debug)]
pub struct Camera {
    pub eye: [f32; 3],
    pub target: [f32; 3],
    pub up: [f32; 3],
    pub fov_y: f32,
    pub width: u32,
    pub height: u32,
}

/// One directional light. `dir` points from the scene towards the sun. The light arriving on a
/// surface facing the sun is `colour * intensity` (irradiance, W/m^2 in renderer units; a
/// diffuse white surface then shows `intensity / pi`).
#[derive(Clone, Debug)]
pub struct Sun {
    pub dir: [f32; 3],
    pub colour: [f32; 3],
    pub intensity: f32,
    /// Radiance multiplier of the visible sun disc in the sky.
    pub disc: f32,
}

#[derive(Clone, Debug)]
pub struct Sky {
    pub zenith: [f32; 3],
    pub horizon: [f32; 3],
    /// Colour below the horizon (where no ground plane is hit).
    pub ground: [f32; 3],
}

#[derive(Clone, Debug)]
pub enum GroundStyle {
    Checker { size: f32, a: [f32; 3], b: [f32; 3] },
    Flat([f32; 3]),
    /// Smooth value-noise blend between two colours; `scale` is the feature size in metres.
    Procedural { scale: f32, a: [f32; 3], b: [f32; 3] },
}

#[derive(Clone, Debug)]
pub struct Ground {
    pub height: f32,
    pub style: GroundStyle,
    /// Distance haze towards the horizon colour, 1/m (0: none).
    pub haze: f32,
}

#[derive(Clone, Debug)]
pub enum Shape {
    Sphere { centre: [f32; 3], radius: f32 },
    /// Axis-aligned box.
    Box { centre: [f32; 3], half: [f32; 3] },
    Capsule { a: [f32; 3], b: [f32; 3], radius: f32 },
}

#[derive(Clone, Debug)]
pub struct Collider {
    pub shape: Shape,
    pub colour: [f32; 3],
    /// 0 diffuse, up to 1 mirror-like (Schlick weighted reflection of sky, ground, other colliders).
    pub reflectivity: f32,
}

pub const MAX_COLLIDERS: usize = 16;

#[derive(Clone, Debug)]
pub struct Scene {
    pub camera: Camera,
    pub sun: Sun,
    pub sky: Sky,
    pub ground: Option<Ground>,
    pub colliders: Vec<Collider>,
    /// When set, the sky and ground are replaced by this constant radiance everywhere (tests,
    /// "flat emissive background"); colliders still draw.
    pub background: Option<[f32; 3]>,
}

impl Scene {
    pub fn new(camera: Camera) -> Self {
        Scene {
            camera,
            sun: Sun { dir: [0.45, 0.75, 0.35], colour: [1.0, 0.96, 0.88], intensity: 3.2, disc: 60.0 },
            sky: Sky { zenith: [0.16, 0.30, 0.62], horizon: [0.62, 0.74, 0.88], ground: [0.22, 0.22, 0.24] },
            ground: Some(Ground {
                height: 0.0,
                style: GroundStyle::Checker { size: 0.5, a: [0.62, 0.62, 0.60], b: [0.30, 0.31, 0.33] },
                haze: 0.012,
            }),
            colliders: Vec::new(),
            background: None,
        }
    }
}

// ── Volume ───────────────────────────────────────────────────────────────────

/// Optical description of one species of a mixed volume.
#[derive(Clone, Copy, Debug)]
pub struct SpeciesVolume {
    /// Extinction per unit fraction, 1/m.
    pub extinction: f32,
    pub albedo: [f32; 3],
}

/// Where the volume's colour comes from.
pub enum VolumeColour<'a> {
    /// One albedo everywhere.
    Uniform([f32; 3]),
    /// `vec4<f32>` per cell, rgb albedo (w ignored), same indexing as the extinction grid.
    PerCell(&'a wgpu::Buffer),
    /// `vec4<f32>` per cell of species fractions (up to 4). Extinction is `sum f_k ext_k` and the
    /// albedo the extinction-weighted mean; the extinction buffer is then not read.
    Species { fractions: &'a wgpu::Buffer, species: [SpeciesVolume; 4] },
}

/// A density grid in world space: cell `(x, y, z)` is at `origin + (x + .5, y + .5, z + .5) * dx`,
/// index `x + nx * (y + ny * z)` (the solver's convention).
pub struct VolumeSource<'a> {
    pub dims: [u32; 3],
    pub origin: [f32; 3],
    pub dx: f32,
    /// f32 extinction per cell, 1/m. Required unless the colour mode is `Species`.
    pub extinction: Option<&'a wgpu::Buffer>,
    pub colour: VolumeColour<'a>,
    /// Multiplier on the extinction (1.0 = as given).
    pub extinction_scale: f32,
}

#[derive(Clone, Debug)]
pub struct VolumeSettings {
    /// Henyey-Greenstein anisotropy.
    pub anisotropy: f32,
    /// Add the network's learned multiple scattering (false: single scattering only).
    pub network: bool,
    /// Strength of the network's term (1: as trained).
    pub ms_strength: f32,
    /// Steps between network evaluations along a ray (1: every step).
    pub ms_interval: u32,
    /// Upper bound of march steps per ray.
    pub max_steps: u32,
    /// March step in cells.
    pub step_cells: f32,
    /// 0: the feature's four coarse probes toward the sun; n: n finer probes.
    pub self_shadow_steps: u32,
    /// Strength of the sky/bounce ambient single scattering (the shipped feature has none: 0 matches it).
    pub ambient: f32,
}

impl Default for VolumeSettings {
    fn default() -> Self {
        VolumeSettings {
            anisotropy: 0.4,
            network: true,
            ms_strength: 1.0,
            ms_interval: 2,
            max_steps: 192,
            step_cells: 1.0,
            self_shadow_steps: 12,
            ambient: 1.0,
        }
    }
}

// ── Liquid ───────────────────────────────────────────────────────────────────

#[derive(Clone, Copy, Debug)]
pub struct LiquidSpecies {
    /// Beer-Lambert absorption per channel, 1/m.
    pub absorption: [f32; 3],
    /// In-scatter colour per metre inside the liquid (what lights the water from within).
    pub scatter: [f32; 3],
}

impl LiquidSpecies {
    pub fn water() -> Self {
        LiquidSpecies { absorption: [1.1, 0.28, 0.1], scatter: [0.012, 0.045, 0.07] }
    }
}

pub enum LiquidField<'a> {
    /// `vec4<f32>` per particle: xyz position, w species index (0..3) as a float.
    Particles { buffer: &'a wgpu::Buffer, count: u32, spacing: f32 },
    /// Signed distance grid (f32 per cell, negative inside), same indexing as the volume grid.
    Sdf { buffer: &'a wgpu::Buffer, dims: [u32; 3], origin: [f32; 3], dx: f32 },
}

pub struct LiquidSource<'a> {
    pub field: LiquidField<'a>,
    /// World box the particles live in (ignored for an SDF, which is its own box).
    pub box_min: [f32; 3],
    pub box_max: [f32; 3],
    pub species: [LiquidSpecies; 4],
    /// Iso level. Particles: fraction of the rest density (0.5 puts the surface on the geometric
    /// boundary of a uniform lattice; ~0.3 keeps single droplets visible). SDF: the level set.
    pub iso: f32,
    pub ior: f32,
    /// Grid cell size for the splatted field (default `spacing / 2`).
    pub cell: Option<f32>,
    /// Splat kernel radius in particle spacings (default 1.6; wider smooths particle-scale bumps, costs cubically).
    pub kernel: Option<f32>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DebugView {
    Beauty,
    /// 1 where the primary ray hits the liquid iso-surface, else 0.
    LiquidMask,
    /// Liquid normals as colours.
    LiquidNormals,
}

#[derive(Clone, Debug)]
pub struct RenderOptions {
    /// Samples per pixel (jittered, accumulated).
    pub samples: u32,
    pub volume: VolumeSettings,
    /// Optical depth per metre that liquid casts on the ground and colliders (soft shadow).
    pub liquid_shadow: f32,
    pub debug: DebugView,
    /// Wait for the GPU and record `Renderer::last_ms`.
    pub measure: bool,
}

impl Default for RenderOptions {
    fn default() -> Self {
        RenderOptions { samples: 1, volume: VolumeSettings::default(), liquid_shadow: 1.2, debug: DebugView::Beauty, measure: false }
    }
}

/// Liquid surface reconstruction and shading options, set on `Renderer::look`. The default (all zero / off) is the
/// plain kernel-density iso-surface of `LiquidSource::iso`.
#[derive(Clone, Debug)]
pub struct LiquidLook {
    /// Mean-position surface (Zhu-Bridson style) with particle radius `mean_position_r0 * spacing`; 0 = density iso-surface.
    pub mean_position_r0: f32,
    /// Narrow-band blur sweeps of the field after the splat (mean-position surface only) and the weight of each (0..1).
    pub blur_passes: u32,
    pub blur: f32,
    /// Bit mask of box walls (bit 2a: low side of axis a, bit 2a+1: high side) that reflect the particles into the field,
    /// so liquid meets a closed wall with a flat surface (0 = no mirroring).
    pub mirror_walls: u32,
    /// Longest axis of the splat grid in cells (default 256).
    pub max_cells_axis: u32,
    /// Foam and spray whitening gain (0 = off) and the particle speed (m/s) at which it saturates (needs `Renderer::liquid_velocity`).
    pub foam: f32,
    pub foam_speed: f32,
    /// Approximate caustics on the ground under the liquid (0 = off): see render.wgsl `liq_caustic`.
    pub caustics: f32,
    /// Sun glint strength on the liquid surface (0 = off).
    pub glint: f32,
}

impl Default for LiquidLook {
    fn default() -> Self {
        LiquidLook { mean_position_r0: 0.0, blur_passes: 0, blur: 0.5, mirror_walls: 0, max_cells_axis: 256, foam: 0.0, foam_speed: 3.0, caustics: 0.0, glint: 0.0 }
    }
}
