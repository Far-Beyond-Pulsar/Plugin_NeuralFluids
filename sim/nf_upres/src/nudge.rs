//! Scale nudging: relax a fine `FluidSystem` toward a coarse one running the same scene (GPU, in the solvers' own buffers).
use nf_core::Gpu;
use nf_solver::FluidSystem;
use std::sync::Arc;
use wgpu::*;

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum NudgeMode {
    /// density and velocity
    Both,
    /// velocity only (the fine density is advected freely in the nudged flow)
    VelocityOnly,
}

pub struct Nudger {
    gpu: Arc<Gpu>,
    lp_dens: ComputePipeline,
    nudge_dens: ComputePipeline,
    lp_vel: ComputePipeline,
    nudge_vel: ComputePipeline,
    bg_dens: BindGroup,
    bg_vel: Vec<BindGroup>,
    dims_c: [u32; 3],
    dims_h: [u32; 3],
    mode: NudgeMode,
    _keep: Vec<Buffer>,
}

fn pipe(gpu: &Gpu, module: &ShaderModule, entry: &str) -> ComputePipeline {
    gpu.device.create_compute_pipeline(&ComputePipelineDescriptor {
        label: Some(entry),
        layout: None,
        module,
        entry_point: Some(entry),
        compilation_options: Default::default(),
        cache: None,
    })
}

impl Nudger {
    pub fn new(gpu: &Arc<Gpu>, hi: &FluidSystem, co: &FluidSystem, alpha_dens: f32, alpha_vel: f32, mode: NudgeMode) -> Nudger {
        let r = hi.cfg.dims[0] / co.cfg.dims[0];
        let dims_c = co.cfg.dims;
        let dims_h = hi.cfg.dims;
        let module = gpu.device.create_shader_module(ShaderModuleDescriptor { label: Some("nudge"), source: ShaderSource::Wgsl(include_str!("../shaders/nudge.wgsl").into()) });
        let (lp_dens, nudge_dens, lp_vel, nudge_vel) = (pipe(gpu, &module, "lp_dens"), pipe(gpu, &module, "nudge_dens"), pipe(gpu, &module, "lp_vel"), pipe(gpu, &module, "nudge_vel"));
        let nc = (dims_c[0] * dims_c[1] * dims_c[2]) as u64;
        let diff_c = gpu.storage("nudge diff c", nc * 4);
        let mut keep = vec![diff_c.clone()];
        let mk_p = |axis: u32, alpha: f32| -> Buffer {
            let b = gpu.storage("nudge p", 32);
            let words: [u32; 8] = [dims_c[0], dims_c[1], dims_c[2], r, axis, alpha.to_bits(), 0, 0];
            gpu.upload(&b, &words);
            b
        };
        let bind = |pl: &ComputePipeline, bufs: &[(u32, &Buffer)]| -> BindGroup {
            let bgl = pl.get_bind_group_layout(0);
            let entries: Vec<BindGroupEntry> = bufs.iter().map(|(i, b)| BindGroupEntry { binding: *i, resource: b.as_entire_binding() }).collect();
            gpu.device.create_bind_group(&BindGroupDescriptor { label: None, layout: &bgl, entries: &entries })
        };
        let pd = mk_p(0, alpha_dens);
        // one bind group serves both density entries? they use different binding subsets, so each pipeline gets its own
        let bg_dens = bind(&lp_dens, &[(0, &pd), (1, &hi.c), (2, &co.c), (3, &diff_c)]);
        keep.push(pd.clone());
        let mut bg_vel = vec![];
        let hv = [&hi.g.u, &hi.g.v, &hi.g.w];
        let cv = [&co.g.u, &co.g.v, &co.g.w];
        let mut axis_bufs = vec![];
        for a in 0..3 {
            let mut fd = dims_c;
            fd[a] += 1;
            let dv = gpu.storage("nudge diff v", (fd[0] * fd[1] * fd[2]) as u64 * 4);
            let pa = mk_p(a as u32, alpha_vel);
            axis_bufs.push((pa, dv));
        }
        for a in 0..3 {
            let (pa, dv) = &axis_bufs[a];
            bg_vel.push(bind(&lp_vel, &[(0, pa), (4, hv[a]), (5, cv[a]), (6, dv)]));
            bg_vel.push(bind(&nudge_vel, &[(0, pa), (4, hv[a]), (6, dv), (7, &hi.g.label)]));
        }
        let bg_nd = bind(&nudge_dens, &[(0, &pd), (1, &hi.c), (3, &diff_c), (7, &hi.g.label)]);
        bg_vel.push(bg_nd);
        for (pa, dv) in axis_bufs {
            keep.push(pa);
            keep.push(dv);
        }
        Nudger { gpu: gpu.clone(), lp_dens, nudge_dens, lp_vel, nudge_vel, bg_dens, bg_vel, dims_c, dims_h, mode, _keep: keep }
    }

    fn groups(n: u32) -> (u32, u32) {
        let g = (n + 63) / 64;
        if g > 65535 { (65535, (g + 65534) / 65535) } else { (g, 1) }
    }

    /// Record one nudging step (call after both systems stepped; submit before the next `step`).
    pub fn encode(&self, enc: &mut CommandEncoder) {
        let nc = self.dims_c[0] * self.dims_c[1] * self.dims_c[2];
        let nh = self.dims_h[0] * self.dims_h[1] * self.dims_h[2];
        let mut pass = enc.begin_compute_pass(&ComputePassDescriptor { label: Some("nudge"), timestamp_writes: None });
        if self.mode == NudgeMode::Both {
            pass.set_pipeline(&self.lp_dens);
            pass.set_bind_group(0, &self.bg_dens, &[]);
            let (x, y) = Self::groups(nc);
            pass.dispatch_workgroups(x, y, 1);
            pass.set_pipeline(&self.nudge_dens);
            pass.set_bind_group(0, &self.bg_vel[6], &[]);
            let (x, y) = Self::groups(nh);
            pass.dispatch_workgroups(x, y, 1);
        }
        for a in 0..3usize {
            let mut fc = self.dims_c;
            fc[a] += 1;
            let mut fh = self.dims_h;
            fh[a] += 1;
            pass.set_pipeline(&self.lp_vel);
            pass.set_bind_group(0, &self.bg_vel[2 * a], &[]);
            let (x, y) = Self::groups(fc[0] * fc[1] * fc[2]);
            pass.dispatch_workgroups(x, y, 1);
            pass.set_pipeline(&self.nudge_vel);
            pass.set_bind_group(0, &self.bg_vel[2 * a + 1], &[]);
            let (x, y) = Self::groups(fh[0] * fh[1] * fh[2]);
            pass.dispatch_workgroups(x, y, 1);
        }
    }

    pub fn apply(&self) {
        let mut enc = self.gpu.device.create_command_encoder(&Default::default());
        self.encode(&mut enc);
        self.gpu.queue.submit([enc.finish()]);
    }
}
