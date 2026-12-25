//! Neural fluids's scene rows: the component's source rows placed into the rows
//! the march reads (a row join), the volume's transform coming from its owner.
//! The obstacle table places the frame's collision sources flagged for fluids
//! (`helio_frame_api::collision`; physics derives them from its colliders) at
//! their owners into the rows the simulation reads; with no producer the
//! source buffer is absent and the table places nothing.

use helio_frame_api::collision;
use helio_scene_join::{
    placement::GATE_HIDDEN, BufferKey, Placement, RowJoin, RowJoinKeys, RowTable,
};

const VOLUME_PLACEMENT: Placement = Placement::new(
    "neural_fluids_volumes",
    include_str!("../shaders/rows_neural_fluids_volume.wgsl"),
)
.from_owner();

/// A source row: local size vec4, then the `NeuralFluidsVolumeRow` with
/// its matrix and half extents left to the join.
pub const VOLUME_SOURCE_ROW_BYTES: u64 = 16 + size_of::<crate::NeuralFluidsVolumeRow>() as u64;
/// The source word of `enabled` (after the size vec4 and the matrix).
const VOLUME_ENABLED_WORD: u32 = 4 + 12;

/// Where neural fluids's own source rows live.
#[derive(Clone, Copy, Debug)]
pub struct NeuralFluidsRowSources {
    /// The volumes' source rows (`neural_fluids_sources`).
    pub volumes: BufferKey,
}

/// Neural fluids's row join over the source rows at `sources`.
pub fn scene_rows(
    device: &wgpu::Device,
    keys: RowJoinKeys,
    sources: NeuralFluidsRowSources,
) -> RowJoin {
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
                (size_of::<crate::NeuralFluidsVolumeRow>() / 4) as u32,
                GATE_HIDDEN,
            )
            .placed_by(VOLUME_PLACEMENT)
            .gated_on(VOLUME_ENABLED_WORD)
            .packed(crate::MAX_VOLUMES),
            collision::table(
                "Neural Fluids Rows Obstacles",
                crate::NEURAL_FLUIDS_OBSTACLE_ROWS.key(),
                collision::effects::FLUIDS,
                crate::MAX_OBSTACLES,
            ),
        ],
    )
}
