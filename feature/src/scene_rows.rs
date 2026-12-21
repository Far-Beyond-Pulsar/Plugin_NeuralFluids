//! Neural fluids's scene rows: the component's source rows placed into the rows
//! the march reads (a row join), the volume's transform coming from its owner.
//! The obstacle table places colliders' source rows (physics derives them
//! under [`helio_neural_fog_api::NEURAL_FOG_OBSTACLE_SOURCES_BUFFER`]) at
//! their owners into the rows the simulation reads; with no physics plugin
//! the source buffer is absent and the join places nothing.

use helio_scene_join::{
    placement::GATE_HIDDEN, BufferKey, Placement, RowJoin, RowJoinKeys, RowTable,
};

pub use helio_neural_fog_api::{NEURAL_FOG_OBSTACLE_GATE_WORD, NEURAL_FOG_OBSTACLE_SOURCE_ROW_BYTES};

const VOLUME_PLACEMENT: Placement = Placement::new(
    "neural_fluids_volumes",
    include_str!("../shaders/rows_neural_fluids_volume.wgsl"),
)
.from_owner();

/// A collider's obstacle placement (`rows_neural_fluids_obstacle.wgsl`).
pub(crate) const OBSTACLE_PLACEMENT: Placement = Placement::new(
    "neural_fluids_obstacles",
    include_str!("../shaders/rows_neural_fluids_obstacle.wgsl"),
)
.from_owner();

/// A source row: local size vec4, then the `NeuralFluidsVolumeRow` (44 words) with
/// its matrix and half extents left to the join.
pub const VOLUME_SOURCE_ROW_BYTES: u64 = 48 * 4;
/// The source word of `enabled` (after the size vec4 and the matrix).
const VOLUME_ENABLED_WORD: u32 = 4 + 12;

/// Where neural fluids's source rows live.
#[derive(Clone, Copy, Debug)]
pub struct NeuralFluidsRowSources {
    /// The volumes' source rows (`neural_fluids_sources`).
    pub volumes: BufferKey,
    /// The colliders' obstacle source rows (physics derives them).
    pub obstacles: BufferKey,
}

/// Neural fluids's row join over the source rows at `sources`.
pub fn scene_rows(device: &wgpu::Device, keys: RowJoinKeys, sources: NeuralFluidsRowSources) -> RowJoin {
    RowJoin::new(
        device,
        "NeuralFluidsRows",
        keys,
        vec![
            RowTable::new(
                "Neural Fluids Rows Volumes",
                BufferKey::of(crate::NEURAL_FLUIDS_VOLUMES),
                sources.volumes,
                VOLUME_SOURCE_ROW_BYTES,
                44,
                GATE_HIDDEN,
            )
            .placed_by(VOLUME_PLACEMENT)
            .gated_on(VOLUME_ENABLED_WORD)
            .packed(crate::MAX_VOLUMES),
            RowTable::new(
                "Neural Fluids Rows Obstacles",
                BufferKey::of(crate::NEURAL_FLUIDS_OBSTACLES),
                sources.obstacles,
                NEURAL_FOG_OBSTACLE_SOURCE_ROW_BYTES,
                20,
                GATE_HIDDEN,
            )
            .placed_by(OBSTACLE_PLACEMENT)
            .gated_on(NEURAL_FOG_OBSTACLE_GATE_WORD)
            .packed(crate::MAX_OBSTACLES),
        ],
    )
}
