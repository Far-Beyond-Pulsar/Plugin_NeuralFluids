//! `ColliderTable`: the colliders a gas or liquid reads, on the GPU, and the tile mask that bounds what a point
//! query visits.
//!
//! * Records: [`ColliderRecord`]s (`shaders/colliders.wgsl`), record 0 the header (count, mask words), at most
//!   `capacity` colliders. Written by [`ColliderTable::upload`] from [`Collider`]s on the CPU (only when they
//!   differ from what the table holds), or by a host on the GPU straight into [`ColliderTable::buffer`] and
//!   [`ColliderTable::mask_args`] (Pulsar's gather of the frame's colliders) followed by
//!   [`ColliderTable::written_on_gpu`].
//! * Tile mask: per 8^3-cell tile (the culling's tiles), one bit per collider whose bounds, grown by the
//!   table's margin, reach the tile (`shaders/coll_mask.wgsl`, one thread per tile and word). A cell or particle
//!   query visits only its tile's colliders, so a step costs O(cells x colliders near each cell), not O(cells x
//!   colliders). Rebuilt only when the records changed (an upload, a GPU write, kinematic motion), by an
//!   indirect dispatch the writer sizes: a table without colliders runs none.
//! * Kinematic colliders (CPU-made, [`Collider::moving`]) move on the GPU by `velocity * dt`
//!   (`shaders/coll_advance.wgsl`), so several steps in one submission each see their own pose.
use crate::domain::{Collider, ColliderRecord};
use crate::kernels::{groups1, Ctx, Params, Pipes, Rec};
use nf_core::{Encoder, Gpu};
use std::sync::Arc;
use wgpu::Buffer;

/// Colliders a table holds by default: room for a busy scene around one volume (the host's cull of the frame's
/// colliders against the volume's box picks which), 32 KB of records and 32 bytes of mask per 8^3 tile.
pub const DEFAULT_MAX_COLLIDERS: u32 = 256;

pub struct ColliderTable {
    records: Buffer,
    mask: Buffer,
    /// the mask dispatch's indirect arguments (`coll_mask_groups`)
    args: Buffer,
    capacity: u32,
    dims: [u32; 3],
    dx: f32,
    ctx: Ctx,
    /// the records come from the CPU (`upload`), not a host's GPU writes
    cpu: bool,
    /// what the records hold when the CPU wrote them last (`None` after a GPU write or kinematic motion)
    uploaded: Option<Vec<ColliderRecord>>,
    scratch: Vec<ColliderRecord>,
    kinematic: bool,
    /// seconds of kinematic motion not yet applied on the GPU
    pending_dt: f32,
    /// the margin the mask was last built with (`None`: rebuild)
    built: Option<f32>,
}

/// `coll_mask_groups` of `shaders/colliders.wgsl`.
fn mask_groups(count: u32, tiles: u32) -> u32 {
    (tiles * count.div_ceil(32)).div_ceil(256)
}

impl ColliderTable {
    /// A table for a grid of `dims` cells of `dx` metres holding up to `capacity` colliders (rounded up to a
    /// multiple of 32, at least 32).
    pub fn new(
        gpu: &Arc<Gpu>,
        pipes: &Arc<Pipes>,
        dims: [u32; 3],
        dx: f32,
        capacity: u32,
    ) -> ColliderTable {
        let capacity = capacity.max(1).next_multiple_of(32);
        let words = capacity / 32;
        let tiles = dims.map(|d| d.div_ceil(8)).iter().product::<u32>();
        assert!(
            mask_groups(capacity, tiles) <= 65535,
            "collider table too large for the grid"
        );
        let records = gpu.storage(
            "colliders",
            (capacity as u64 + 1) * std::mem::size_of::<ColliderRecord>() as u64,
        );
        let mask = gpu.storage("collider tile mask", tiles as u64 * words as u64 * 4);
        let args = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("collider mask args"),
            size: 16,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::INDIRECT
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut t = ColliderTable {
            records,
            mask,
            args,
            capacity,
            dims,
            dx,
            ctx: Ctx::new(gpu, pipes),
            cpu: true,
            uploaded: None,
            scratch: Vec::with_capacity(capacity as usize + 1),
            kinematic: false,
            pending_dt: 0.0,
            built: None,
        };
        t.upload(&[]);
        t
    }

    /// The records (`capacity + 1` [`ColliderRecord`]s, the header first) a host may write on the GPU.
    pub fn buffer(&self) -> &Buffer {
        &self.records
    }
    /// The indirect arguments of the mask's dispatch: whoever writes the records on the GPU writes
    /// `coll_mask_groups(count, tiles)`, 1, 1 (`shaders/colliders.wgsl`).
    pub fn mask_args(&self) -> &Buffer {
        &self.args
    }
    /// The tile mask (the header's words, u32 each, per 8^3 tile; tiles x fastest).
    pub fn mask_buffer(&self) -> &Buffer {
        &self.mask
    }
    pub fn capacity(&self) -> u32 {
        self.capacity
    }
    /// The grid's 8^3-cell tiles.
    pub fn tiles(&self) -> u32 {
        self.dims.map(|d| d.div_ceil(8)).iter().product()
    }
    /// Bytes the table holds on the GPU.
    pub fn bytes(&self) -> u64 {
        self.records.size() + self.mask.size() + self.args.size()
    }

    /// Replace the records with `colliders` (the first `capacity`); written only when they differ from what
    /// the table holds. The mask is rebuilt before the next step.
    pub fn upload(&mut self, colliders: &[Collider]) {
        let colliders = &colliders[..colliders.len().min(self.capacity as usize)];
        self.cpu = true;
        self.scratch.clear();
        self.scratch
            .push(ColliderRecord::header(colliders.len() as u32));
        self.scratch.extend(colliders.iter().map(Collider::record));
        self.kinematic = colliders.iter().any(|c| c.kinematic);
        self.pending_dt = 0.0;
        if self.uploaded.as_ref() == Some(&self.scratch) {
            return;
        }
        self.ctx
            .gpu
            .queue
            .write_buffer(&self.records, 0, bytemuck::cast_slice(&self.scratch));
        let groups = mask_groups(colliders.len() as u32, self.tiles());
        self.ctx
            .gpu
            .queue
            .write_buffer(&self.args, 0, bytemuck::cast_slice(&[groups, 1, 1, 0]));
        self.uploaded = Some(self.scratch.clone());
        self.built = None;
    }

    /// A host wrote the records (header included) and [`ColliderTable::mask_args`] on the GPU, recorded before the
    /// next step: the mask is
    /// rebuilt before the next step, and CPU uploads stop until [`ColliderTable::upload`] is called again.
    pub fn written_on_gpu(&mut self) {
        self.cpu = false;
        self.uploaded = None;
        self.kinematic = false;
        self.pending_dt = 0.0;
        self.built = None;
    }

    /// Whether the records come from the CPU ([`ColliderTable::upload`]) rather than a host's GPU writes.
    pub fn from_cpu(&self) -> bool {
        self.cpu
    }

    /// Kinematic colliders move by `dt` seconds of their velocity before the next query (recorded by
    /// [`ColliderTable::encode_prepare`]).
    pub fn advance(&mut self, dt: f32) {
        if self.kinematic {
            self.pending_dt += dt;
        }
    }

    /// A new submission (the owning system calls it): the parameters recorded for the last one are no longer
    /// needed.
    pub fn begin_submit(&mut self) {
        self.ctx.reset();
    }

    /// Before the kernels that read the colliders: the pending kinematic motion, then the mask (grown by
    /// `margin` metres) if anything changed. Nothing when nothing did.
    pub fn encode_prepare<E: Encoder + ?Sized>(&mut self, enc: &mut E, margin: f32) {
        let moved = self.kinematic && self.pending_dt > 0.0;
        if !moved && self.built == Some(margin) {
            return;
        }
        {
            let mut rec = Rec::new(&mut self.ctx, enc);
            if moved {
                let p = Params {
                    f: [self.pending_dt, 0.0, 0.0, 0.0],
                    ..Default::default()
                };
                rec.dispatch("coll_advance", &[&self.records], p, groups1(self.capacity));
            }
            let p = Params {
                d: [self.dims[0], self.dims[1], self.dims[2], 0],
                f: [self.dx, margin, 0.0, 0.0],
                ..Default::default()
            };
            rec.dispatch_indirect("coll_mask", &[&self.records, &self.mask], p, &self.args, 0);
        }
        if moved {
            // the records no longer hold what the CPU wrote: the next upload writes, even the same pose
            self.uploaded = None;
        }
        self.ctx.flush();
        self.pending_dt = 0.0;
        self.built = Some(margin);
    }
}
