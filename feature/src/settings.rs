//! Neural fluids's host settings (`helio_settings`): how it is computed. What the
//! fluid is made of (its species, buoyancy, emitter) is its components'.
//!
//! Every simulation setting that trades physical exactness for speed is opt-in:
//! the defaults run the solver as faithfully as it was measured
//! (`sim/nf_solver/SETTINGS.md`): the `faithful` preset, its own pressure solve,
//! the CFL sub-step count and no interpolation between simulation states.

use helio_settings::{choice, integer, number, pick, toggle, Group, Resolved};
use helio_settings::{following, quality_preset};
use nf_solver::{ProjectionKind, QualityLevel};

pub static NEURAL_FLUIDS: Group = Group {
    key: "neural_fluids",
    title: "Neural Fluids",
    description: "Fluid volumes with multiple scattering from a small network",
    settings: &[
        toggle(
            "enabled",
            "Neural Fluids",
            "Neural Fluids",
            true,
            "Compute neural fluids volumes. Off, the frame has no neural fluids pass",
        ),
        following(quality_preset!(Text: "quarter", "half", "half", "full"), pick(
            "resolution",
            "Neural Fluids Resolution",
            "Quality",
            &[
                choice("quarter", "Quarter (each side /4)"),
                choice("half", "Half (each side /2)"),
                choice("full", "Full"),
            ],
            "half",
            "The march's resolution against the frame's",
        )),
        following(quality_preset!(Text: "32", "64", "64", "128"), pick(
            "steps",
            "Neural Fluids Steps",
            "Quality",
            &[
                choice("32", "32 (Low)"),
                choice("64", "64 (Medium)"),
                choice("96", "96 (High)"),
                choice("128", "128 (as trained)"),
            ],
            "64",
            "Samples along each ray through a volume",
        )),
        following(quality_preset!(Text: "4", "2", "2", "1"), pick(
            "network_rate",
            "Neural Fluids Network Rate",
            "Quality",
            &[
                choice("1", "Every step"),
                choice("2", "Every 2nd step"),
                choice("4", "Every 4th step"),
            ],
            "2",
            "How often the multiple-scattering network runs along a ray",
        )),
        toggle(
            "local_lights",
            "Neural Fluids Local Lights",
            "Lights",
            true,
            "Point and spot lights light the volumes (single scattering only)",
        ),
        number(
            "temporal_blend",
            "Neural Fluids Responsiveness",
            "Temporal",
            (0.03, 0.5, 0.01),
            0.1,
            "How much of each frame the volumes take: lower is smoother and slower to follow changes",
        ),
        following(quality_preset!(Text: "32", "48", "64", "96"), pick(
            "simulation_resolution",
            "Neural Fluids Simulation Resolution",
            "Simulation",
            &[
                choice("32", "32 (Low)"),
                choice("48", "48"),
                choice("64", "64 (Medium)"),
                choice("96", "96"),
                choice("128", "128 (High)"),
            ],
            "64",
            "Cells along the longest side of a simulated or liquid volume's grid (the others follow its proportions); memory and compute grow with the cube",
        )),
        pick(
            "simulation_quality",
            "Neural Fluids Simulation Quality",
            "Simulation",
            &[
                choice("fastest", "Fastest (culled, half-precision reads, 1 V-cycle)"),
                choice("fast", "Fast (1 V-cycle, first-order traces)"),
                choice("balanced", "Balanced (1 V-cycle)"),
                choice("faithful", "Faithful (as measured)"),
                choice("max", "Max (3 cycles, third-order traces)"),
            ],
            "faithful",
            "The solver's preset: every level below Faithful trades physical exactness for speed (see the solver's SETTINGS.md)",
        ),
        pick(
            "simulation_pressure",
            "Neural Fluids Pressure Solve",
            "Simulation",
            &[
                choice("preset", "The quality preset's"),
                choice("multigrid_1", "Multigrid, 1 V-cycle"),
                choice("multigrid_2", "Multigrid, 2 V-cycles"),
                choice("multigrid_3", "Multigrid, 3 V-cycles"),
                choice("exact", "Conjugate gradient to 1e-6 (reference, slow)"),
            ],
            "preset",
            "How the incompressibility (pressure) solve runs; fewer cycles leave more divergence",
        ),
        pick(
            "simulation_rate",
            "Neural Fluids Simulation Rate",
            "Simulation",
            &[
                choice("30", "30 steps per second"),
                choice("60", "60 steps per second"),
                choice("120", "120 steps per second"),
            ],
            "60",
            "Fixed simulation steps per second of the scene's clock, whatever the frame rate",
        ),
        integer(
            "simulation_max_steps",
            "Neural Fluids Simulation Steps Per Frame",
            "Simulation",
            (1, 8),
            4,
            "At most this many simulation steps in one frame: a slower frame drops the rest of its backlog instead of catching up",
        ),
        pick(
            "simulation_substeps",
            "Neural Fluids Simulation Sub-steps",
            "Simulation",
            &[
                choice("auto", "Automatic (CFL for gases, the preset's for liquids)"),
                choice("1", "1"),
                choice("2", "2"),
                choice("4", "4"),
            ],
            "auto",
            "Sub-steps per simulation step; a fixed count below what the flow needs lets fast flow skip cells",
        ),
        toggle(
            "simulation_interpolate",
            "Neural Fluids Simulation Interpolation",
            "Simulation",
            false,
            "Draw frames between two simulation states as their blend (smoother at frame rates above the simulation rate; fast thin features ghost)",
        ),
        integer(
            "simulation_memory",
            "Neural Fluids Simulation Memory (MB)",
            "Simulation",
            (64, 8192),
            1024,
            "Video memory all simulated and liquid volumes may hold together; a volume that would exceed it holds no medium",
        ),
    ],
};

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NeuralFluidsSettings {
    pub enabled: bool,
    /// The march's grid is the frame's size over this.
    pub divisor: u32,
    pub steps: u32,
    /// Steps between network evaluations.
    pub ms_interval: u32,
    pub local_lights: bool,
    pub temporal_blend: f32,
    /// Cells along the longest side of a simulated volume's grid (and the
    /// density band's side).
    pub sim_side: u32,
    /// The solver's preset.
    pub sim_quality: QualityLevel,
    /// The pressure solve, when not the preset's.
    pub sim_projection: Option<ProjectionKind>,
    /// Fixed simulation steps per second.
    pub sim_rate_hz: f32,
    /// At most this many steps per frame.
    pub sim_max_steps: u32,
    /// Sub-steps per step, when fixed.
    pub sim_substeps: Option<u32>,
    /// Draw the blend of the last two simulation states.
    pub sim_interpolate: bool,
    /// Bytes all simulations may hold together.
    pub sim_memory_bytes: u64,
}

impl Default for NeuralFluidsSettings {
    fn default() -> Self {
        Self::from_settings(&NEURAL_FLUIDS.defaults())
    }
}

impl NeuralFluidsSettings {
    pub fn from_settings(settings: &Resolved) -> Self {
        debug_assert!(std::ptr::eq(settings.group(), &NEURAL_FLUIDS));
        let mg = |vcycles| {
            Some(ProjectionKind::Multigrid {
                vcycles,
                pre: 2,
                post: 2,
            })
        };
        Self {
            enabled: settings.bool("enabled"),
            divisor: match settings.text("resolution") {
                "full" => 1,
                "quarter" => 4,
                _ => 2,
            },
            steps: settings.text("steps").parse().unwrap_or(64),
            ms_interval: settings.text("network_rate").parse().unwrap_or(2),
            local_lights: settings.bool("local_lights"),
            temporal_blend: settings.number("temporal_blend") as f32,
            sim_side: settings.text("simulation_resolution").parse().unwrap_or(64),
            sim_quality: match settings.text("simulation_quality") {
                "fastest" => QualityLevel::Fastest,
                "fast" => QualityLevel::Fast,
                "balanced" => QualityLevel::Balanced,
                "max" => QualityLevel::Max,
                _ => QualityLevel::Faithful,
            },
            sim_projection: match settings.text("simulation_pressure") {
                "multigrid_1" => mg(1),
                "multigrid_2" => mg(2),
                "multigrid_3" => mg(3),
                "exact" => Some(ProjectionKind::Exact),
                _ => None,
            },
            sim_rate_hz: settings.text("simulation_rate").parse().unwrap_or(60.0),
            sim_max_steps: (settings.number("simulation_max_steps") as u32).clamp(1, 8),
            sim_substeps: settings.text("simulation_substeps").parse().ok(),
            sim_interpolate: settings.bool("simulation_interpolate"),
            sim_memory_bytes: (settings.number("simulation_memory").max(64.0) as u64) << 20,
        }
    }
}
