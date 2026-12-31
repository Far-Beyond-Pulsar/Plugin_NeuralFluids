//! Density shapes: what a volume's `shape_key` names, how it is made (a
//! trained preset family, or a volume of a `.vol` file), and the one 3D atlas
//! holding the shapes the volumes in the level use.
//!
//! A component registers its source ([`register`]) when it derives its row, so
//! the key the row carries can be turned back into data. The pass reads which
//! keys the live rows hold (an asynchronous readback), makes missing shapes on
//! a worker and keeps at most [`crate::MAX_SHAPES`] in an atlas stacked along
//! z, `R8Unorm` with mips, about 2.4 MB a shape.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use crate::presets::VolumeKind;
use crate::volume::{build_mip_bytes, parse_vol_bytes, MipMode, VolumeData};
use crate::{MAX_SHAPES, SHAPE_SIDE};

/// Mip levels a slot keeps: 128 down to 1.
pub const SHAPE_MIPS: u32 = 8;
/// Frames between checks of a file's modification time.
const RELOAD_CHECK_FRAMES: u32 = 120;

/// Where a shape comes from.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum ShapeSource {
    Preset {
        kind: VolumeKind,
        seed: u32,
    },
    /// Volume `index` of the `.vol` file at `path`.
    File {
        path: PathBuf,
        index: u32,
        files: ShapeFiles,
    },
}

/// How the host reads a `.vol` file: the pass only parses it, and has no say
/// in where projects are stored. Both may block, and are called on a worker.
/// Not part of which shape a source names, so any two compare equal.
#[derive(Clone, Copy, Debug)]
pub struct ShapeFiles {
    pub read: fn(&Path) -> Result<Vec<u8>, String>,
    /// When the file last changed, in nanoseconds; `None` if unknown.
    pub modified: fn(&Path) -> Option<u128>,
}

impl PartialEq for ShapeFiles {
    fn eq(&self, _: &Self) -> bool {
        true
    }
}

impl Eq for ShapeFiles {}

impl std::hash::Hash for ShapeFiles {
    fn hash<H: std::hash::Hasher>(&self, _: &mut H) {}
}

impl ShapeSource {
    /// The row's 32-bit name for this shape (FNV-1a, never 0).
    pub fn key(&self) -> u32 {
        let mut hash = 0x811c_9dc5_u32;
        let mut feed = |bytes: &[u8]| {
            for &b in bytes {
                hash = (hash ^ u32::from(b)).wrapping_mul(0x0100_0193);
            }
        };
        match self {
            ShapeSource::Preset { kind, seed } => {
                feed(&[0, *kind as u8]);
                feed(&seed.to_le_bytes());
            }
            ShapeSource::File { path, index, .. } => {
                feed(&[1]);
                feed(path.to_string_lossy().as_bytes());
                feed(&index.to_le_bytes());
            }
        }
        hash.max(1)
    }

    /// Makes the shape: CPU work or a file read, call it off the frame.
    pub fn load(&self) -> Result<Shape, String> {
        let volume = match self {
            ShapeSource::Preset { kind, seed } => {
                crate::presets::generate_volume(*kind, *seed, SHAPE_SIDE)
            }
            ShapeSource::File { path, index, files } => {
                let bytes = (files.read)(path)?;
                let mut volumes = parse_vol_bytes(&bytes)?;
                let count = volumes.len();
                if *index as usize >= count {
                    return Err(format!(
                        "{}: volume {index} asked, the file holds {count}",
                        path.display()
                    ));
                }
                volumes.swap_remove(*index as usize)
            }
        };
        Ok(Shape::from_volume(&volume))
    }

    /// When its file last changed. Asks the host: call it off the frame.
    fn modified(&self) -> Option<u128> {
        match self {
            ShapeSource::Preset { .. } => None,
            ShapeSource::File { path, files, .. } => (files.modified)(path),
        }
    }
}

/// A shape ready for its atlas slot: [`SHAPE_MIPS`] levels, the finest first.
pub struct Shape {
    pub mips: Vec<Vec<u8>>,
}

impl Shape {
    pub fn from_volume(volume: &VolumeData) -> Self {
        let dims = [SHAPE_SIDE; 3];
        let base = if volume.dims == dims {
            volume.data.clone()
        } else {
            resample(volume, SHAPE_SIDE)
        };
        let mut mips = build_mip_bytes(dims, &base, MipMode::Average);
        mips.truncate(SHAPE_MIPS as usize);
        Self { mips }
    }
}

/// Trilinear resample of a volume to a cube of `side` voxels.
fn resample(volume: &VolumeData, side: u32) -> Vec<u8> {
    let [dx, dy, dz] = volume.dims.map(|d| d as usize);
    let at = |x: usize, y: usize, z: usize| {
        f32::from(volume.data[(z.min(dz - 1) * dy + y.min(dy - 1)) * dx + x.min(dx - 1)])
    };
    let n = side as usize;
    let coord = |i: usize, size: usize| {
        (((i as f32 + 0.5) / n as f32) * size as f32 - 0.5).clamp(0.0, size as f32 - 1.0)
    };
    let mut out = Vec::with_capacity(n * n * n);
    for z in 0..n {
        let qz = coord(z, dz);
        for y in 0..n {
            let qy = coord(y, dy);
            for x in 0..n {
                let qx = coord(x, dx);
                let (x0, y0, z0) = (qx as usize, qy as usize, qz as usize);
                let (fx, fy, fz) = (qx.fract(), qy.fract(), qz.fract());
                let lerp = |a: f32, b: f32, t: f32| a + (b - a) * t;
                let plane = |z: usize| {
                    lerp(
                        lerp(at(x0, y0, z), at(x0 + 1, y0, z), fx),
                        lerp(at(x0, y0 + 1, z), at(x0 + 1, y0 + 1, z), fx),
                        fy,
                    )
                };
                out.push(lerp(plane(z0), plane(z0 + 1), fz).round() as u8);
            }
        }
    }
    out
}

fn registry() -> &'static Mutex<HashMap<u32, ShapeSource>> {
    static REGISTRY: OnceLock<Mutex<HashMap<u32, ShapeSource>>> = OnceLock::new();
    REGISTRY.get_or_init(Default::default)
}

/// Remembers `source` under its key and returns the key.
pub fn register(source: ShapeSource) -> u32 {
    let key = source.key();
    let mut table = registry().lock().unwrap_or_else(|e| e.into_inner());
    table.entry(key).or_insert(source);
    key
}

/// The source registered under `key`.
pub fn source_of(key: u32) -> Option<ShapeSource> {
    let table = registry().lock().unwrap_or_else(|e| e.into_inner());
    table.get(&key).cloned()
}

enum Entry {
    Loading(std::sync::mpsc::Receiver<Result<Shape, String>>),
    Ready(Shape),
    Failed,
}

struct Held {
    entry: Mutex<Entry>,
    /// The file's modification time when it was read, once the job has it.
    modified: Arc<OnceLock<Option<u128>>>,
    /// Set by a check that found the file changed: the shape is made again.
    stale: Arc<AtomicBool>,
}

struct Atlas {
    texture: wgpu::Texture,
    view: wgpu::TextureView,
    /// The key in each slot.
    keys: Vec<u32>,
}

/// The shapes of one renderer and their atlas.
#[derive(Default)]
pub struct ShapeCache {
    held: HashMap<u32, Held>,
    atlas: Option<Atlas>,
    frames: u32,
}

impl ShapeCache {
    /// Loads what `wanted` needs (the first [`MAX_SHAPES`] distinct keys), drops
    /// the rest and rebuilds the atlas when its set of ready shapes changed.
    pub fn update(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, wanted: &[u32]) {
        self.frames = self.frames.wrapping_add(1);
        let mut keys: Vec<u32> = wanted.iter().copied().filter(|&k| k != 0).collect();
        keys.sort_unstable();
        keys.dedup();
        if keys.len() > MAX_SHAPES as usize {
            if self.frames % 600 == 1 {
                tracing::warn!(
                    "neural fluids: {} density shapes in use, only {MAX_SHAPES} are drawn",
                    keys.len()
                );
            }
            keys.truncate(MAX_SHAPES as usize);
        }
        self.held.retain(|key, _| keys.contains(key));
        if self.frames.is_multiple_of(RELOAD_CHECK_FRAMES) {
            self.held.retain(|&key, held| {
                let Some(source) = source_of(key) else {
                    return false;
                };
                if held.stale.load(Ordering::Relaxed) {
                    return false;
                }
                check(source, held);
                true
            });
        }
        let mut ready = Vec::with_capacity(keys.len());
        for &key in &keys {
            let Some(source) = source_of(key) else {
                continue;
            };
            let held = self.held.entry(key).or_insert_with(|| start(source));
            let entry = held.entry.get_mut().unwrap_or_else(|e| e.into_inner());
            if let Entry::Loading(receiver) = entry {
                match receiver.try_recv() {
                    Ok(Ok(shape)) => *entry = Entry::Ready(shape),
                    Ok(Err(error)) => {
                        tracing::warn!("neural fluids shape: {error}");
                        *entry = Entry::Failed;
                    }
                    Err(std::sync::mpsc::TryRecvError::Disconnected) => *entry = Entry::Failed,
                    Err(std::sync::mpsc::TryRecvError::Empty) => {}
                }
            }
            if matches!(entry, Entry::Ready(_)) {
                ready.push(key);
            }
        }
        if self.atlas.as_ref().map(|a| a.keys.as_slice()) != Some(ready.as_slice()) {
            self.atlas = (!ready.is_empty()).then(|| self.build(device, queue, ready));
        }
    }

    fn build(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, keys: Vec<u32>) -> Atlas {
        let slots = keys.len() as u32;
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("Neural Fluids Density Atlas"),
            size: wgpu::Extent3d {
                width: SHAPE_SIDE,
                height: SHAPE_SIDE,
                depth_or_array_layers: SHAPE_SIDE * slots,
            },
            mip_level_count: SHAPE_MIPS,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D3,
            format: wgpu::TextureFormat::R8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        for (slot, key) in keys.iter().enumerate() {
            let Some(held) = self.held.get_mut(key) else {
                continue;
            };
            let entry = held.entry.get_mut().unwrap_or_else(|e| e.into_inner());
            let Entry::Ready(shape) = entry else {
                continue;
            };
            for (level, data) in shape.mips.iter().enumerate() {
                let side = SHAPE_SIDE >> level;
                queue.write_texture(
                    wgpu::TexelCopyTextureInfo {
                        texture: &texture,
                        mip_level: level as u32,
                        // Each slot is `side` deep at this level.
                        origin: wgpu::Origin3d {
                            x: 0,
                            y: 0,
                            z: side * slot as u32,
                        },
                        aspect: wgpu::TextureAspect::All,
                    },
                    data,
                    wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(side),
                        rows_per_image: Some(side),
                    },
                    wgpu::Extent3d {
                        width: side,
                        height: side,
                        depth_or_array_layers: side,
                    },
                );
            }
        }
        let view = texture.create_view(&Default::default());
        Atlas {
            texture,
            view,
            keys,
        }
    }

    /// Whether a shape's job has not been taken yet, which a later
    /// [`Self::update`] does.
    pub fn loading(&self) -> bool {
        self.held.values().any(|held| {
            let entry = held.entry.lock().unwrap_or_else(|e| e.into_inner());
            matches!(*entry, Entry::Loading(_))
        })
    }

    /// The atlas and the key in each of its slots, once a shape is ready.
    pub fn atlas(&self) -> Option<(&wgpu::TextureView, &[u32])> {
        self.atlas.as_ref().map(|a| (&a.view, a.keys.as_slice()))
    }

    /// The atlas's size in bytes (its mips included).
    pub fn bytes(&self) -> u64 {
        self.atlas.as_ref().map_or(0, |a| {
            let slots = u64::from(a.texture.size().depth_or_array_layers / SHAPE_SIDE);
            (0..SHAPE_MIPS)
                .map(|m| u64::from(SHAPE_SIDE >> m).pow(3) * slots)
                .sum()
        })
    }
}

fn start(source: ShapeSource) -> Held {
    let modified = Arc::new(OnceLock::new());
    let seen = modified.clone();
    let (sender, receiver) = std::sync::mpsc::channel();
    helio_tasks::submit(
        helio_tasks::JobSpec::new("Make a neural fluids density shape").owner("neural_fluids"),
        move |_| {
            // Before the read, so a change during it is seen at the next check.
            let _ = seen.set(source.modified());
            let _ = sender.send(source.load());
        },
    );
    Held {
        entry: Mutex::new(Entry::Loading(receiver)),
        modified,
        stale: Arc::default(),
    }
}

/// Marks `held` stale, on a worker, if its file changed since it was read.
fn check(source: ShapeSource, held: &Held) {
    if !matches!(source, ShapeSource::File { .. }) {
        return;
    }
    let Some(&read) = held.modified.get() else {
        return;
    };
    let stale = held.stale.clone();
    helio_tasks::submit(
        helio_tasks::JobSpec::new("Check a neural fluids shape file").owner("neural_fluids"),
        move |_| {
            if source.modified() != read {
                stale.store(true, Ordering::Relaxed);
            }
        },
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_shape_is_loading_until_an_update_takes_it() {
        let mut cache = ShapeCache::default();
        assert!(!cache.loading());
        let source = ShapeSource::File {
            path: "shapes/cloud.vol".into(),
            index: 0,
            files: ShapeFiles {
                read: |_| Err("no file".into()),
                modified: |_| None,
            },
        };
        // However soon its job ends, only `update` takes what it made.
        cache.held.insert(source.key(), start(source));
        assert!(cache.loading());
    }

    #[test]
    fn a_vol_file_is_read_through_its_host() {
        let files = ShapeFiles {
            read: |path| Err(format!("host was asked for {}", path.display())),
            modified: |_| Some(1),
        };
        let source = ShapeSource::File {
            path: "shapes/cloud.vol".into(),
            index: 0,
            files,
        };
        let error = source.load().err().expect("the host's error");
        assert_eq!(error, "host was asked for shapes/cloud.vol");
        assert_eq!(source.modified(), Some(1));
    }
}
