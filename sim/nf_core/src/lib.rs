//! GPU context, buffer helpers and the recording seam shared by every crate of the solver.
//!
//! * [`Gpu`]: a device and queue. [`Gpu::from_parts`] wraps a host's device (an engine records the solver into
//!   its own frame); with the `standalone` feature [`Gpu::new`] makes a headless device of its own.
//! * [`Encoder`] / [`ComputeRecorder`]: what the solver records into. A plain `wgpu::CommandEncoder` is one; a
//!   host implements them over its own command stream, so the solver's dispatches land in the host's frame
//!   (no submit of the solver's own).
//! * With `standalone`: blocking readbacks ([`Gpu::read`], [`Gpu::sync`]) and [`GpuTimer`]. Without it nothing
//!   in this crate waits on the GPU.
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

pub struct Gpu {
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    pub adapter_name: String,
    /// `TIMESTAMP_QUERY` + `TIMESTAMP_QUERY_INSIDE_ENCODERS` were granted (see `GpuTimer`)
    pub timestamps: bool,
    /// `SHADER_F16` was granted (`enable f16;` works in WGSL)
    pub f16: bool,
    /// bytes of the storage buffers made through [`Gpu::storage`] (what one solver holds when each solver has
    /// its own `Gpu`, see [`Gpu::from_parts`])
    allocated: AtomicU64,
}

impl Gpu {
    /// A context over a device the caller already has (an engine's). Cheap: the device and queue are handles.
    /// Each solver instance may get its own context so [`Gpu::allocated_bytes`] is what that solver holds.
    pub fn from_parts(device: wgpu::Device, queue: wgpu::Queue) -> Arc<Gpu> {
        let features = device.features();
        let timestamps = features.contains(
            wgpu::Features::TIMESTAMP_QUERY | wgpu::Features::TIMESTAMP_QUERY_INSIDE_ENCODERS,
        );
        let f16 = features.contains(wgpu::Features::SHADER_F16);
        Arc::new(Gpu {
            device,
            queue,
            adapter_name: String::new(),
            timestamps,
            f16,
            allocated: AtomicU64::new(0),
        })
    }

    /// A headless high-performance device, or `None` when the machine has no adapter.
    #[cfg(feature = "standalone")]
    pub fn new() -> Option<Arc<Gpu>> {
        let instance = wgpu::Instance::default();
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            ..Default::default()
        }))
        .ok()?;
        let info = adapter.get_info();
        let mut limits = adapter.limits();
        limits.max_storage_buffers_per_shader_stage =
            limits.max_storage_buffers_per_shader_stage.min(16);
        // optional features, requested only when the adapter has them (backwards compatible)
        let ts = wgpu::Features::TIMESTAMP_QUERY | wgpu::Features::TIMESTAMP_QUERY_INSIDE_ENCODERS;
        let mut features = wgpu::Features::empty();
        let timestamps = adapter.features().contains(ts);
        if timestamps {
            features |= ts;
        }
        let f16 = adapter.features().contains(wgpu::Features::SHADER_F16)
            && std::env::var_os("NF_NO_F16").is_none();
        if f16 {
            features |= wgpu::Features::SHADER_F16;
        }
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("nf"),
            required_features: features,
            required_limits: limits,
            ..Default::default()
        }))
        .ok()?;
        Some(Arc::new(Gpu {
            device,
            queue,
            adapter_name: info.name,
            timestamps,
            f16,
            allocated: AtomicU64::new(0),
        }))
    }

    pub fn storage(&self, label: &str, bytes: u64) -> wgpu::Buffer {
        let size = bytes.max(16);
        self.allocated.fetch_add(size, Ordering::Relaxed);
        self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })
    }

    /// Bytes of every storage buffer made through this context (released buffers included: a context is made
    /// for one solver and lives as long as it).
    pub fn allocated_bytes(&self) -> u64 {
        self.allocated.load(Ordering::Relaxed)
    }

    pub fn upload<T: bytemuck::Pod>(&self, buf: &wgpu::Buffer, data: &[T]) {
        self.queue.write_buffer(buf, 0, bytemuck::cast_slice(data));
    }

    /// Blocking readback of `count` elements.
    #[cfg(feature = "standalone")]
    pub fn read<T: bytemuck::Pod>(&self, buf: &wgpu::Buffer, count: usize) -> Vec<T> {
        let bytes = (count * std::mem::size_of::<T>()) as u64;
        let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("readback"),
            size: bytes.max(4),
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut enc = self.device.create_command_encoder(&Default::default());
        enc.copy_buffer_to_buffer(buf, 0, &staging, 0, bytes);
        self.queue.submit([enc.finish()]);
        let slice = staging.slice(..);
        slice.map_async(wgpu::MapMode::Read, |_| {});
        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
        let out = bytemuck::cast_slice(&slice.get_mapped_range().unwrap()).to_vec();
        out
    }

    /// Wait for all submitted work (for timing).
    #[cfg(feature = "standalone")]
    pub fn sync(&self) {
        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
    }
}

// ---------------------------------------------------------------- recording seam

/// A compute pass the solver records dispatches into.
pub trait ComputeRecorder {
    fn set_pipeline(&mut self, pipeline: &wgpu::ComputePipeline);
    fn set_bind_group(&mut self, index: u32, group: &wgpu::BindGroup, offsets: &[u32]);
    fn dispatch(&mut self, x: u32, y: u32, z: u32);
    fn dispatch_indirect(&mut self, args: &wgpu::Buffer, offset: u64);
}

/// A command stream the solver records into: one compute pass per stage plus buffer copies and clears. Every
/// step of the solver records through this, so a host's frame encoder and a standalone `wgpu::CommandEncoder`
/// run the same commands.
pub trait Encoder {
    type Pass<'p>: ComputeRecorder
    where
        Self: 'p;
    fn begin_compute(&mut self, label: &str) -> Self::Pass<'_>;
    fn copy_buffer(
        &mut self,
        src: &wgpu::Buffer,
        src_offset: u64,
        dst: &wgpu::Buffer,
        dst_offset: u64,
        bytes: u64,
    );
    fn clear_buffer(&mut self, buf: &wgpu::Buffer, offset: u64, size: Option<u64>);
    /// The plain wgpu encoder underneath, when there is one (the learned projection records its own passes).
    fn wgpu_encoder(&mut self) -> Option<&mut wgpu::CommandEncoder> {
        None
    }
}

impl ComputeRecorder for wgpu::ComputePass<'_> {
    fn set_pipeline(&mut self, pipeline: &wgpu::ComputePipeline) {
        wgpu::ComputePass::set_pipeline(self, pipeline)
    }
    fn set_bind_group(&mut self, index: u32, group: &wgpu::BindGroup, offsets: &[u32]) {
        wgpu::ComputePass::set_bind_group(self, index, group, offsets)
    }
    fn dispatch(&mut self, x: u32, y: u32, z: u32) {
        self.dispatch_workgroups(x, y, z)
    }
    fn dispatch_indirect(&mut self, args: &wgpu::Buffer, offset: u64) {
        self.dispatch_workgroups_indirect(args, offset)
    }
}

impl Encoder for wgpu::CommandEncoder {
    type Pass<'p> = wgpu::ComputePass<'p>;
    fn begin_compute(&mut self, label: &str) -> wgpu::ComputePass<'_> {
        self.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some(label),
            timestamp_writes: None,
        })
    }
    fn copy_buffer(
        &mut self,
        src: &wgpu::Buffer,
        src_offset: u64,
        dst: &wgpu::Buffer,
        dst_offset: u64,
        bytes: u64,
    ) {
        self.copy_buffer_to_buffer(src, src_offset, dst, dst_offset, bytes)
    }
    fn clear_buffer(&mut self, buf: &wgpu::Buffer, offset: u64, size: Option<u64>) {
        wgpu::CommandEncoder::clear_buffer(self, buf, offset, size)
    }
    fn wgpu_encoder(&mut self) -> Option<&mut wgpu::CommandEncoder> {
        Some(self)
    }
}

/// A small value (one `u32`) copied out of a GPU buffer and read back without waiting: `request` records the
/// copy, `after_submit` starts the map once the copy was submitted, `poll` returns the value once mapped. The
/// solver's CFL estimate uses it one step late, so a frame never waits for the GPU.
pub struct AsyncWord {
    staging: wgpu::Buffer,
    state: WordState,
    ready: Arc<std::sync::atomic::AtomicBool>,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum WordState {
    Idle,
    /// the copy is recorded; the map starts after the submit that carries it
    Copied,
    Mapping,
}

impl AsyncWord {
    pub fn new(device: &wgpu::Device, label: &str) -> AsyncWord {
        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: 4,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        AsyncWord {
            staging,
            state: WordState::Idle,
            ready: Arc::new(std::sync::atomic::AtomicBool::new(false)),
        }
    }
    /// Record the copy of the first word of `src` when no read is pending; returns whether it did.
    pub fn request<E: Encoder + ?Sized>(&mut self, enc: &mut E, src: &wgpu::Buffer) -> bool {
        if self.state != WordState::Idle {
            return false;
        }
        enc.copy_buffer(src, 0, &self.staging, 0, 4);
        self.state = WordState::Copied;
        true
    }
    /// Start mapping a copy that was recorded before the last submit. Call after that submit (an engine: on the
    /// next frame, whose recording follows the previous frame's submit).
    pub fn after_submit(&mut self) {
        if self.state == WordState::Copied {
            self.ready.store(false, Ordering::Release);
            let flag = self.ready.clone();
            self.staging
                .slice(..)
                .map_async(wgpu::MapMode::Read, move |r| {
                    if r.is_ok() {
                        flag.store(true, Ordering::Release)
                    }
                });
            self.state = WordState::Mapping;
        }
    }
    /// The word once its map completed (the device is polled by whoever drives it; this never waits).
    pub fn poll(&mut self) -> Option<u32> {
        if self.state != WordState::Mapping || !self.ready.load(Ordering::Acquire) {
            return None;
        }
        let v = {
            let r = self.staging.slice(..).get_mapped_range().ok()?;
            u32::from_le_bytes([r[0], r[1], r[2], r[3]])
        };
        self.staging.unmap();
        self.state = WordState::Idle;
        Some(v)
    }
}

/// GPU timestamps between points of one command encoder: `mark(enc)` records a timestamp, `resolve(enc)` (once,
/// at the end of the encoder, before submit) copies them, `read()` after the submit returns the elapsed
/// milliseconds between consecutive marks. Needs `Gpu::timestamps`; without it every call is a no-op and
/// `read()` returns an empty vector.
#[cfg(feature = "standalone")]
pub struct GpuTimer {
    set: Option<wgpu::QuerySet>,
    resolve: Option<wgpu::Buffer>,
    staging: Option<wgpu::Buffer>,
    cap: u32,
    used: u32,
    period_ns: f32,
}

#[cfg(feature = "standalone")]
impl GpuTimer {
    pub fn new(gpu: &Gpu, capacity: u32) -> GpuTimer {
        if !gpu.timestamps {
            return GpuTimer {
                set: None,
                resolve: None,
                staging: None,
                cap: 0,
                used: 0,
                period_ns: 0.0,
            };
        }
        let bytes = capacity as u64 * 8;
        GpuTimer {
            set: Some(gpu.device.create_query_set(&wgpu::QuerySetDescriptor {
                label: Some("nf timer"),
                ty: wgpu::QueryType::Timestamp,
                count: capacity,
            })),
            resolve: Some(gpu.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("nf timer resolve"),
                size: bytes,
                usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            })),
            staging: Some(gpu.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("nf timer staging"),
                size: bytes,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })),
            cap: capacity,
            used: 0,
            period_ns: gpu.queue.get_timestamp_period(),
        }
    }
    pub fn enabled(&self) -> bool {
        self.set.is_some()
    }
    pub fn reset(&mut self) {
        self.used = 0;
    }
    pub fn mark(&mut self, enc: &mut wgpu::CommandEncoder) {
        if let Some(s) = &self.set {
            assert!(self.used < self.cap, "GpuTimer full");
            enc.write_timestamp(s, self.used);
            self.used += 1;
        }
    }
    pub fn resolve(&mut self, enc: &mut wgpu::CommandEncoder) {
        if let (Some(s), Some(r), Some(st)) = (&self.set, &self.resolve, &self.staging) {
            if self.used > 0 {
                enc.resolve_query_set(s, 0..self.used, r, 0);
                enc.copy_buffer_to_buffer(r, 0, st, 0, self.used as u64 * 8);
            }
        }
    }
    /// Milliseconds between consecutive marks (`used - 1` values). Blocks until the submit is done.
    pub fn read(&self, gpu: &Gpu) -> Vec<f64> {
        let Some(st) = &self.staging else {
            return vec![];
        };
        if self.used < 2 {
            return vec![];
        }
        let slice = st.slice(..self.used as u64 * 8);
        slice.map_async(wgpu::MapMode::Read, |_| {});
        let _ = gpu.device.poll(wgpu::PollType::wait_indefinitely());
        let t: Vec<u64> = bytemuck::cast_slice(&slice.get_mapped_range().unwrap()).to_vec();
        st.unmap();
        t.windows(2)
            .map(|w| w[1].saturating_sub(w[0]) as f64 * self.period_ns as f64 * 1e-6)
            .collect()
    }
}

#[cfg(all(test, feature = "standalone"))]
mod tests {
    use super::*;
    #[test]
    fn roundtrip() {
        let Some(g) = Gpu::new() else { return };
        println!("adapter: {}", g.adapter_name);
        let b = g.storage("t", 64);
        g.upload(&b, &[1.0f32, 2.0, 3.0, 4.0]);
        assert_eq!(g.read::<f32>(&b, 4), vec![1.0, 2.0, 3.0, 4.0]);
        assert_eq!(g.allocated_bytes(), 64);
    }

    #[test]
    fn an_async_word_arrives_without_waiting_in_the_recording() {
        let Some(g) = Gpu::new() else { return };
        let src = g.storage("w", 4);
        g.upload(&src, &[7u32]);
        let mut w = AsyncWord::new(&g.device, "w");
        let mut enc = g.device.create_command_encoder(&Default::default());
        assert!(w.request(&mut enc, &src));
        assert!(!w.request(&mut enc, &src), "one read at a time");
        g.queue.submit([enc.finish()]);
        w.after_submit();
        g.sync();
        assert_eq!(w.poll(), Some(7));
    }
}
