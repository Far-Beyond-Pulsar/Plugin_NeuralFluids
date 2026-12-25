//! Performance and quality settings.
//!
//! Rule: every trade of physical exactness for speed is OPT-IN. `QualitySettings::default()` (and
//! `QualityLevel::Faithful`) is the physically faithful behaviour the solver always had, bit for bit; each
//! field below documents what turning it on costs in accuracy. `SETTINGS.md` lists every setting with its
//! measured effect.
//!
//! Where the settings are read: `FluidConfig::quality` (and `FluidSystem::set_quality`) for everything that
//! changes one step; `SimClock` / `StateBlend` for the simulation rate; `ScaledFluid` for the simulation
//! scale and the `Upsampler` hook.

/// Active-region culling: the grid is cut into 8x8x8 tiles; a tile is *active* when species, speed, a collider
/// or an emitter is nearby (then dilated); advection, cell update and face update run only over the active
/// tiles (compacted list, indirect dispatch). The projection always covers the whole grid, so far-field pressure
/// is still exact; only the *advection* of fields below the thresholds is skipped.
///
/// Cost in accuracy: species below `species_eps` and velocity below `speed_eps` outside the dilated region are
/// frozen for the step (not advected, not decayed) instead of moving; with the thresholds at 0 and any
/// dilation the result equals the full step to rounding (tested). Quantity lost per step is at most
/// `eps` per cell; it does not accumulate for species (they are exactly 0 in the sparse far field) and for the
/// far-field potential flow it is re-projected each step.
#[derive(Clone, Debug, PartialEq)]
pub struct CullSettings {
    /// species fraction above which a cell makes its tile active (0 = any non-zero value)
    pub species_eps: f32,
    /// face speed (m/s) above which a cell makes its tile active (0 = any non-zero value)
    pub speed_eps: f32,
    /// tiles of dilation around active tiles: must cover the distance fields travel in one step
    /// (`substeps * cfl` cells per step; 8 cells per tile). 1 covers the default `max_substeps * cfl = 8`.
    pub dilation_tiles: u32,
    /// metres around a collider / emitter surface that mark a tile active (on top of the tile's own extent)
    pub margin: f32,
}
impl Default for CullSettings {
    fn default() -> Self {
        CullSettings {
            species_eps: 1e-4,
            speed_eps: 2e-2,
            dilation_tiles: 1,
            margin: 0.0,
        }
    }
}

/// Packed-f16 copies of the fields the advection kernels read most. The master fields (and the projection)
/// stay f32; the copy is rebuilt (one small kernel) before each advection sub-step and read through
/// `unpack2x16float`, so it works without the `shader-f16` feature.
///
/// Cost in accuracy: every sampled value carries a relative rounding error of 2^-11 (4.9e-4). For `velocity`
/// that is a position error of 4.9e-4 * (cells travelled) per trace; for `species` it is a rounding of the
/// source field every step (mass drift random-walks; see SETTINGS.md for the measured drift).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct F16Reads {
    pub velocity: bool,
    pub species: bool,
}

/// How the pressure is initialised before the solver iterates.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum WarmStart {
    /// the solution of the previous step (default, best for smooth flows)
    Previous,
    /// q = 0 each step: no memory, costs about one extra V-cycle of accuracy
    Zero,
    /// q * f of the previous step (f in 0..1): damps stale pressure after sudden changes
    Scaled(f32),
    /// q + theta (q - q_previous_step): linear extrapolation in time. Better than `Previous` for
    /// steadily growing flows, worse after sudden changes (emitters switching on, collisions)
    Extrapolated(f32),
}

/// Multigrid cycle shape.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum CycleKind {
    /// V-cycle (default)
    V,
    /// the first `levels` coarse levels are visited twice per cycle (W-cycle on the top of the hierarchy).
    /// Costs `1 + 1/8 .. 1/4` extra work for the coarse part; more robust for strongly varying coefficients.
    W { levels: u32 },
}

/// Solve on the first coarse level only (half resolution), prolong the correction, finish with fine sweeps.
/// Cost in accuracy: the fine-scale (< 2 cells) part of the pressure error is only reduced by `post` sweeps.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HalfRes {
    /// cycles on the coarse level
    pub vcycles: u32,
    /// fine red-black sweep pairs after the correction
    pub post: u32,
}

/// Projection tuning. The default is the unchanged solver.
#[derive(Clone, Debug, PartialEq)]
pub struct ProjectionTuning {
    /// Stop the multigrid cycles once the residual is below `tol * |D|` (relative L2), decided ON THE GPU
    /// (a done flag turns the remaining cycles into zero-size indirect dispatches: no readback). Costs a
    /// residual evaluation per cycle (~0.05 ms at 128^3); saves whole cycles on easy steps.
    /// Cost in accuracy: the divergence left is bounded by `tol` instead of by the fixed cycle count (which is
    /// often better or worse than `tol`); only used with `ProjectionKind::Multigrid`.
    pub early_out: Option<f32>,
    pub cycle: CycleKind,
    /// Half-resolution solve instead of the full V-cycles (only for `Multigrid`).
    pub half_res: Option<HalfRes>,
    pub warm_start: WarmStart,
    /// Project only every `lag`-th step (1 = every step). On the other steps run `lag_sweeps` RBGS sweep pairs
    /// (0 = no projection at all). Cost in accuracy: velocity is not divergence free on lagged steps: the
    /// divergence grows about linearly with the number of lagged steps in a row.
    pub lag: u32,
    pub lag_sweeps: u32,
}
impl Default for ProjectionTuning {
    fn default() -> Self {
        ProjectionTuning {
            early_out: None,
            cycle: CycleKind::V,
            half_res: None,
            warm_start: WarmStart::Previous,
            lag: 1,
            lag_sweeps: 0,
        }
    }
}

/// Simulation rate decoupled from the render rate (see `SimClock`, `StateBlend`).
/// Cost in accuracy: the render shows a blend of two simulation states (a cross-fade, not a new state):
/// fast-moving thin features ghost for up to one simulation interval; the physics itself runs at `hz`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SimRate {
    pub hz: f32,
}

/// Order of the characteristic trace in semi-Lagrangian / MacCormack advection.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum TraceOrder {
    /// one velocity sample: cheapest, first order (curved trajectories drift outward)
    Euler,
    /// midpoint (default)
    Rk2,
    /// third order (Kutta): 3 velocity samples per trace (+50% sampling work)
    Rk3,
}

/// Interpolation of the advected field at the departure point.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Interp {
    /// trilinear (default): monotone, diffusive
    Linear,
    /// Catmull-Rom tricubic clamped to the min/max of the 8 surrounding samples (64 taps, ~3x the sampling
    /// work of one semi-Lagrangian pass): far less numerical diffusion, still bounded
    Cubic,
}

/// Advection options that apply on top of `FluidConfig::{velocity_scheme, species_scheme}`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AdvectionQuality {
    pub trace: TraceOrder,
    /// interpolation of the semi-Lagrangian pass (`Cubic` applies to `AdvectionScheme::SemiLagrangian` fields)
    pub interp: Interp,
    /// strength of the MacCormack correction, 1 = full (default). Values below 1 blend towards semi-Lagrangian
    /// and reduce the grid-scale stripes the unblended correction makes on the velocity.
    pub mc_strength: f32,
}
impl Default for AdvectionQuality {
    fn default() -> Self {
        AdvectionQuality {
            trace: TraceOrder::Rk2,
            interp: Interp::Linear,
            mc_strength: 1.0,
        }
    }
}

/// Divergence free random-phase forcing that keeps plumes from being laminar needles.
/// Cost in accuracy: it is NOT physical turbulence (no energy cascade); it adds kinetic energy where the
/// species is, at `strength` m/s^2. Off by default; the total mass is unaffected (the field is solenoidal).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Turbulence {
    /// acceleration scale (m/s^2) of the forcing
    pub strength: f32,
    /// wavelength (m) of the largest eddies
    pub wavelength: f32,
    /// octaves (each doubles the wavenumber and scales the amplitude by 2^(-1/3)), 1..=4
    pub octaves: u32,
    /// drift speed of the pattern (m/s): the eddies move so the forcing is not frozen
    pub drift: f32,
    /// weight the forcing by the species fraction (only smoke is stirred); false = everywhere
    pub species_mask: bool,
    /// species fraction at which the mask reaches 1
    pub mask_fraction: f32,
    pub seed: u32,
}
impl Default for Turbulence {
    fn default() -> Self {
        Turbulence {
            strength: 2.0,
            wavelength: 0.3,
            octaves: 2,
            drift: 0.5,
            species_mask: true,
            mask_fraction: 0.2,
            seed: 1,
        }
    }
}

/// Every performance / quality setting of a fluid. `Default` is the physically faithful solver.
#[derive(Clone, Debug, PartialEq)]
pub struct QualitySettings {
    /// active-region culling (None = off)
    pub cull: Option<CullSettings>,
    pub f16: F16Reads,
    pub projection: ProjectionTuning,
    /// simulate at this rate, independent of the render rate (consumed by `SimClock`)
    pub sim_rate: Option<SimRate>,
    /// simulate on a grid `sim_scale` times coarser per axis and resample to the render grid
    /// (consumed by `ScaledFluid`; 1 = off). Cost in accuracy: features below `sim_scale` render cells are lost.
    pub sim_scale: u32,
    pub advection: AdvectionQuality,
    pub turbulence: Option<Turbulence>,
}
impl Default for QualitySettings {
    fn default() -> Self {
        QualitySettings {
            cull: None,
            f16: F16Reads::default(),
            projection: ProjectionTuning::default(),
            sim_rate: None,
            sim_scale: 1,
            advection: AdvectionQuality::default(),
            turbulence: None,
        }
    }
}

/// Named levels. `Faithful` is the default (exact) behaviour; the others trade exactness for speed in steps.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum QualityLevel {
    Fastest,
    Fast,
    Balanced,
    Faithful,
    Max,
}
impl QualityLevel {
    pub const ALL: [QualityLevel; 5] = [
        QualityLevel::Fastest,
        QualityLevel::Fast,
        QualityLevel::Balanced,
        QualityLevel::Faithful,
        QualityLevel::Max,
    ];
    pub fn name(self) -> &'static str {
        match self {
            QualityLevel::Fastest => "fastest",
            QualityLevel::Fast => "fast",
            QualityLevel::Balanced => "balanced",
            QualityLevel::Faithful => "faithful",
            QualityLevel::Max => "max",
        }
    }
}

/// The table of presets: the projection kind (cycles) and the other settings of each level.
/// See SETTINGS.md for the measured effect of each row.
#[derive(Clone, Debug, PartialEq)]
pub struct FluidPreset {
    pub level: QualityLevel,
    pub projection: crate::projection::ProjectionKind,
    pub quality: QualitySettings,
}

impl FluidPreset {
    pub fn of(level: QualityLevel) -> FluidPreset {
        use crate::projection::ProjectionKind::Multigrid;
        let mut q = QualitySettings::default();
        let projection;
        match level {
            QualityLevel::Faithful => {
                projection = Multigrid {
                    vcycles: 2,
                    pre: 2,
                    post: 2,
                };
            }
            QualityLevel::Max => {
                projection = Multigrid {
                    vcycles: 3,
                    pre: 2,
                    post: 2,
                };
                q.projection.cycle = CycleKind::W { levels: 1 };
                q.advection.trace = TraceOrder::Rk3;
            }
            QualityLevel::Balanced => {
                projection = Multigrid {
                    vcycles: 1,
                    pre: 2,
                    post: 2,
                };
            }
            QualityLevel::Fast => {
                projection = Multigrid {
                    vcycles: 1,
                    pre: 2,
                    post: 2,
                };
                q.advection.trace = TraceOrder::Euler;
            }
            QualityLevel::Fastest => {
                projection = Multigrid {
                    vcycles: 1,
                    pre: 2,
                    post: 2,
                };
                q.cull = Some(CullSettings {
                    species_eps: 1e-3,
                    ..Default::default()
                });
                q.f16 = F16Reads {
                    velocity: true,
                    species: true,
                };
                q.advection.trace = TraceOrder::Euler;
                q.sim_scale = 1;
            }
        }
        FluidPreset {
            level,
            projection,
            quality: q,
        }
    }
}
