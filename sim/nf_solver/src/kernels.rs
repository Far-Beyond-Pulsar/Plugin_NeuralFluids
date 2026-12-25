//! Kernel registry, per-dispatch parameters (one dynamic-offset uniform arena per recording context), bind-group
//! cache and the pass recorder every GPU module of the solver (and `nf_liquid`) records through.
//!
//! Parameters: each dispatch gets its own 256-byte slot in the context's arena; the arena is written with
//! `queue.write_buffer` before the submit that runs the dispatches, so every slot recorded between two
//! [`Ctx::reset`]s must stay live until that submit. A context therefore holds any number of steps per
//! submission (an engine frame that runs several fixed steps records them all into one encoder): the arena is
//! paged ([`PAGE_BYTES`] each), pages are made the first time a submission needs them and reused after, and
//! [`Ctx::flush`] uploads only what was recorded since the last flush. Steady state: no allocation, no bind
//! group creation (the cache is keyed by kernel, page and buffers, looked up without allocating).
use nf_core::{ComputeRecorder, Encoder, Gpu};
use std::collections::HashMap;
use std::hash::{Hash, Hasher};
use std::num::NonZeroU64;
use std::sync::Arc;
use wgpu::*;

/// 64-byte parameter block every kernel reads as `p` (see `shaders/common.wgsl`); the meaning of each
/// field is documented in the kernel.
#[repr(C)]
#[derive(Clone, Copy, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Params {
    pub d: [u32; 4],
    pub a: [u32; 4],
    pub f: [f32; 4],
    pub g: [f32; 4],
}

pub fn groups3(n: [u32; 3]) -> [u32; 3] {
    [n[0].div_ceil(8), n[1].div_ceil(8), n[2].div_ceil(4)]
}
pub fn groups1(n: u32) -> [u32; 3] {
    let g = n.div_ceil(256);
    assert!(g <= 65535, "1D dispatch too large");
    [g, 1, 1]
}

const SLOT: usize = 256;
/// Bytes of one arena page (256 dispatch slots).
pub const PAGE_BYTES: usize = 64 << 10;

pub struct Kernel {
    pub pipe: ComputePipeline,
    pub bgl: BindGroupLayout,
}

/// A set of compiled kernels a [`Ctx`] dispatches by name.
pub trait KernelSet: Send + Sync + 'static {
    fn kernel(&self, name: &str) -> &Kernel;
}

/// One kernel: binding 0 the parameter block (uniform, dynamic offset), bindings `1..=nbuf` storage buffers
/// (read-only where the source declares `var<storage, read>`), entry point `main`.
pub fn make_kernel(device: &Device, name: &str, src: &str, nbuf: usize) -> Kernel {
    let module = device.create_shader_module(ShaderModuleDescriptor {
        label: Some(name),
        source: ShaderSource::Wgsl(src.into()),
    });
    let ro: Vec<u32> = src
        .lines()
        .filter(|l| l.contains("var<storage, read>"))
        .filter_map(|l| {
            let i = l.find("@binding(")? + 9;
            l[i..].split(')').next()?.parse().ok()
        })
        .collect();
    let mut entries = vec![BindGroupLayoutEntry {
        binding: 0,
        visibility: ShaderStages::COMPUTE,
        ty: BindingType::Buffer {
            ty: BufferBindingType::Uniform,
            has_dynamic_offset: true,
            min_binding_size: NonZeroU64::new(64),
        },
        count: None,
    }];
    for b in 1..=nbuf as u32 {
        entries.push(BindGroupLayoutEntry {
            binding: b,
            visibility: ShaderStages::COMPUTE,
            ty: BindingType::Buffer {
                ty: BufferBindingType::Storage {
                    read_only: ro.contains(&b),
                },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        });
    }
    let bgl = device.create_bind_group_layout(&BindGroupLayoutDescriptor {
        label: Some(name),
        entries: &entries,
    });
    let pl = device.create_pipeline_layout(&PipelineLayoutDescriptor {
        label: Some(name),
        bind_group_layouts: &[Some(&bgl)],
        immediate_size: 0,
    });
    let pipe = device.create_compute_pipeline(&ComputePipelineDescriptor {
        label: Some(name),
        layout: Some(&pl),
        module: &module,
        entry_point: Some("main"),
        compilation_options: Default::default(),
        cache: None,
    });
    Kernel { pipe, bgl }
}

pub struct Pipes {
    map: HashMap<&'static str, Kernel>,
    names: HashMap<(&'static str, u32), &'static str>,
}

impl KernelSet for Pipes {
    fn kernel(&self, name: &str) -> &Kernel {
        self.get(name)
    }
}

/// Kernel variant flags (see `Pipes::variant`): culled (indirect over the active tile list), velocity read as a
/// packed f16 copy, species read as a packed f16 copy.
pub const V_CULL: u32 = 1;
pub const V_HVEL: u32 = 2;
pub const V_HSPEC: u32 = 4;

macro_rules! sh {
    ($n:literal) => {
        include_str!(concat!("../shaders/", $n, ".wgsl"))
    };
}

/// The solver's collider record (`ColliderRecord`): the struct and its pure functions (signed distance, velocity
/// at a point, bounds). The one definition: every kernel that reads colliders includes it, and so does a host
/// that writes records on the GPU (see `ColliderTable::written_on_gpu`).
pub const COLLIDER_WGSL: &str = sh!("colliders");
/// Point queries over a collider table through its tile mask (`coll_inside`, `coll_nearest`): needs the kernel
/// to bind the records as `colls` and the mask as `cmask`.
pub const COLLIDER_QUERY_WGSL: &str = sh!("collider_query");

/// The owner of the hashes the kernels use (`helio_pcg`): the frame's shared WGSL prelude.
const PRELUDE: &str = include_str!(
    "../../../../../../crates/renderer/helio/crates/helio-core/src/shader/prelude.wgsl"
);
/// A kernel that writes this line gets [`PRELUDE`] ahead of it.
const PRELUDE_MARKER: &str = "//!use helio_prelude";

/// `src`, behind the frame's shared prelude when it asks for it.
pub fn with_prelude(src: String) -> String {
    if src.contains(PRELUDE_MARKER) {
        format!("{PRELUDE}\n{src}")
    } else {
        src
    }
}

/// `src` with every line that is `marker` (a whole `// NAME` comment line) replaced by `with`. Works on whatever
/// line endings the checkout gave the file (matching `"// NAME\n"` silently missed every CRLF shader, which left
/// the kernel without the code it calls).
///
/// # Panics
/// When no line is the marker.
pub fn splice(src: &str, marker: &str, with: &str) -> String {
    let mut out = String::with_capacity(src.len() + with.len());
    let mut found = false;
    for line in src.lines() {
        if line.trim() == marker {
            out.push_str(with);
            found = true;
        } else {
            out.push_str(line);
        }
        out.push('\n');
    }
    assert!(found, "shader has no `{marker}` line");
    out
}

/// One kernel as it is compiled.
pub struct KernelSource {
    /// The name it is dispatched by (`base`, or `base#flags` for a variant).
    pub name: &'static str,
    pub base: &'static str,
    /// Its `V_*` flags.
    pub flags: u32,
    pub src: String,
    /// Storage buffers it binds (bindings `1..=nbuf`).
    pub nbuf: usize,
}

fn leak(s: String) -> &'static str {
    Box::leak(s.into_boxed_str())
}

/// Entry point of a culled variant: one indirect workgroup pair per active 8^3 tile (`tile_cell` maps the
/// invocation to a cell of the tile list in binding `nbuf + 1`).
fn cull_variant(src: &str, nbuf: usize, kind: &str) -> String {
    let body = src.split("// ENTRY").next().unwrap();
    let entry = match kind {
        "cell" => "  body(g);\n",
        // faces owned by the cell: the low face of each axis, plus the high face of the last cell of each axis
        "faces" => "  body(g);\n  for (var a = 0u; a < 3u; a++) { if (g[a] + 1u == n[a]) { var g2 = g; g2[a] += 1u; body(g2); } }\n",
        // one axis (p.a.x) of face-centred data
        "axis" => "  body(g);\n  let a = p.a.x;\n  if (g[a] + 1u == n[a]) { var g2 = g; g2[a] += 1u; body(g2); }\n",
        _ => unreachable!(),
    };
    format!(
        "{body}\n@group(0) @binding({b}) var<storage, read> tlist: array<u32>;\n\
         fn tile_cell(wid: vec3<u32>, lid: vec3<u32>) -> vec3<u32> {{\n\
         \x20 let td = (p.d.xyz + vec3<u32>(7u)) / 8u;\n\
         \x20 let t = tlist[wid.x >> 1u];\n\
         \x20 return vec3<u32>((t % td.x) * 8u + lid.x, ((t / td.x) % td.y) * 8u + lid.y, (t / (td.x * td.y)) * 8u + lid.z + 4u * (wid.x & 1u));\n}}\n\
         @compute @workgroup_size(8, 8, 4)\n\
         fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {{\n\
         \x20 let g = tile_cell(wid, lid);\n  let n = p.d.xyz;\n  if (g.x >= n.x || g.y >= n.y || g.z >= n.z) {{ return; }}\n{entry}}}\n",
        b = nbuf + 1
    )
}

impl Pipes {
    /// Compile every kernel on `gpu`'s device (~70 pipelines: hundreds of ms; an engine builds them off its
    /// frame with [`Pipes::build`]).
    pub fn new(gpu: &Gpu) -> Arc<Pipes> {
        Self::build(&gpu.device)
    }
    /// Compile every kernel on `device`.
    pub fn build(device: &Device) -> Arc<Pipes> {
        let mut map = HashMap::new();
        let mut names = HashMap::new();
        for k in Self::sources() {
            names.insert((k.base, k.flags), k.name);
            map.insert(k.name, make_kernel(device, k.name, &k.src, k.nbuf));
        }
        Arc::new(Pipes { map, names })
    }
    /// The assembled source of every kernel and variant [`Pipes::build`] compiles.
    pub fn sources() -> Vec<KernelSource> {
        let common = sh!("common");
        let stencil = sh!("stencil");
        // the emitters' record and the colliders'; kernels that test points against colliders also get the
        // tile-mask queries
        let scene = format!("{}\n{COLLIDER_WGSL}", sh!("scene_common"));
        let scene_query = format!("{scene}\n{COLLIDER_QUERY_WGSL}");
        let (scene, scene_query) = (scene.as_str(), scene_query.as_str());
        let vel = sh!("velsample");
        // the template uses a bare `T`; avoid clobbering identifiers by substituting a unique token
        let tp = |arr: &str, ty: &str, load: &str| -> String {
            sh!("samp_tpl")
                .replace("LOAD_EXPR", load)
                .replace("ARR", arr)
                .replace("TYPE_T", ty)
        };
        let mut v: Vec<KernelSource> = Vec::new();
        macro_rules! add {
            ($name:expr, $body:expr, $nbuf:expr) => {{
                let name: &'static str = $name;
                let src = format!("{common}\n{}", $body);
                v.push(KernelSource {
                    name,
                    base: name,
                    flags: 0,
                    src,
                    nbuf: $nbuf,
                });
            }};
        }
        let with_stencil = |s: &str| splice(s, "// STENCIL", stencil);
        add!("fill", sh!("fill"), 1);
        add!("copy", sh!("copy"), 2);
        add!("divergence", sh!("divergence"), 7);
        add!("rbgs", &with_stencil(sh!("rbgs")), 6);
        add!("jacobi", &with_stencil(sh!("jacobi")), 7);
        add!("residual", &with_stencil(sh!("residual")), 7);
        add!("apply_dot", &with_stencil(sh!("apply_dot")), 7);
        add!("resid_restrict", &with_stencil(sh!("resid_restrict")), 8);
        add!("prolong", sh!("prolong"), 7);
        add!("coarsen", sh!("coarsen"), 8);
        add!("coarse_solve", sh!("coarse_solve"), 6);
        add!("grad", sh!("grad"), 8);
        add!("sum_reduce", sh!("sum_reduce"), 3);
        add!("dot2", sh!("dot2"), 5);
        add!("scalar", sh!("scalar"), 2);
        add!("sub_mean", sh!("sub_mean"), 3);
        add!("cg_update", sh!("cg_update"), 6);
        add!("cg_pupdate", sh!("cg_pupdate"), 3);
        add!("gate_args", sh!("gate_args"), 3);
        add!("scale_buf", sh!("scale_buf"), 1);
        add!("extrap", sh!("extrap"), 2);
        add!("lerp_f", sh!("lerp_f"), 3);
        add!("upsample_v4", sh!("upsample_v4"), 2);
        add!("upsample_f1", sh!("upsample_f1"), 2);
        add!("pack_f1", sh!("pack_f1"), 2);
        add!("pack_v4", sh!("pack_v4"), 2);
        add!(
            "tile_mark",
            &splice(sh!("tile_mark"), "// SCENE_COMMON", scene_query),
            8
        );
        add!(
            "coll_mask",
            &format!("{COLLIDER_WGSL}\n{}", sh!("coll_mask")),
            2
        );
        add!(
            "coll_advance",
            &format!("{COLLIDER_WGSL}\n{}", sh!("coll_advance")),
            1
        );
        add!("tile_compact", sh!("tile_compact"), 5);
        add!("tile_args", sh!("tile_args"), 2);
        add!(
            "turbulence",
            &with_prelude(sh!("turbulence").to_string()),
            7
        );
        // advection: every combination of culled / f16 velocity / f16 species
        let adv = |s: &str, flags: u32, vec_phi: bool| -> String {
            let hv = flags & V_HVEL != 0;
            let hs = flags & V_HSPEC != 0;
            let mut s = s.to_string();
            let vload = "unpack2x16float(ARR[ii >> 1u])[ii & 1u]";
            if hv {
                for a in ["uu", "vv", "ww"] {
                    s = s.replace(&format!("{a}: array<f32>;"), &format!("{a}: array<u32>;"));
                }
            }
            let (phi_load, phi_at, phi_ty) = if vec_phi {
                if hs {
                    s = s.replace("phi: array<vec4<f32>>;", "phi: array<vec2<u32>>;");
                    ("vec4<f32>(unpack2x16float(ARR[ii].x), unpack2x16float(ARR[ii].y))", "fn phi_at(i: u32) -> vec4<f32> { let q = phi[i]; return vec4<f32>(unpack2x16float(q.x), unpack2x16float(q.y)); }", "vec4<f32>")
                } else {
                    (
                        "ARR[ii]",
                        "fn phi_at(i: u32) -> vec4<f32> { return phi[i]; }",
                        "vec4<f32>",
                    )
                }
            } else {
                (
                    "ARR[ii]",
                    "fn phi_at(i: u32) -> f32 { return phi[i]; }",
                    "f32",
                )
            };
            let velocity = if hv { vload } else { "ARR[ii]" };
            [
                ("// SAMP_UU", tp("uu", "f32", velocity)),
                ("// SAMP_VV", tp("vv", "f32", velocity)),
                ("// SAMP_WW", tp("ww", "f32", velocity)),
                ("// SAMP_PHI", tp("phi", phi_ty, phi_load)),
                ("// SAMP_HAT", tp("hat", phi_ty, "ARR[ii]")),
                ("// PHI_AT", phi_at.to_string()),
                ("// VELSAMPLE", vel.to_string()),
            ]
            .iter()
            .fold(s, |s, (marker, with)| splice(&s, marker, with))
        };
        let mut variants: Vec<(&'static str, u32, String, usize, &str)> = Vec::new();
        for flags in 0..8u32 {
            let base = if flags & V_CULL != 0 {
                cull_variant(&adv(sh!("advect_scalar"), flags, true), 6, "cell")
            } else {
                adv(sh!("advect_scalar"), flags, true)
            };
            variants.push((
                "advect_scalar",
                flags,
                base,
                if flags & V_CULL != 0 { 7 } else { 6 },
                "",
            ));
        }
        for flags in [0, V_CULL, V_HVEL, V_CULL | V_HVEL] {
            let base = if flags & V_CULL != 0 {
                cull_variant(&adv(sh!("advect_vel"), flags, false), 6, "axis")
            } else {
                adv(sh!("advect_vel"), flags, false)
            };
            variants.push((
                "advect_vel",
                flags,
                base,
                if flags & V_CULL != 0 { 7 } else { 6 },
                "",
            ));
        }
        let cu = splice(sh!("cell_update"), "// SCENE_COMMON", scene_query);
        variants.push(("cell_update", 0, cu.clone(), 10, ""));
        variants.push(("cell_update", V_CULL, cull_variant(&cu, 10, "cell"), 11, ""));
        let fc = splice(sh!("faces"), "// SCENE_COMMON", scene);
        variants.push(("faces", 0, fc.clone(), 11, ""));
        variants.push(("faces", V_CULL, cull_variant(&fc, 11, "faces"), 12, ""));
        variants.push((
            "copy_tiles4",
            V_CULL,
            cull_variant(sh!("copy_tiles4"), 2, "cell"),
            3,
            "",
        ));
        variants.push((
            "copy_tiles_f",
            V_CULL,
            cull_variant(sh!("copy_tiles_f"), 2, "axis"),
            3,
            "",
        ));
        for (base, flags, body, nbuf, _) in variants {
            let name: &'static str = if flags == 0 {
                base
            } else {
                leak(format!("{base}#{flags}"))
            };
            v.push(KernelSource {
                name,
                base,
                flags,
                src: format!("{common}\n{body}"),
                nbuf,
            });
        }
        add!("sum4", sh!("sum4"), 2);
        add!("scalar4", sh!("scalar4"), 2);
        add!("rescale", sh!("rescale"), 2);
        add!("maxvel", sh!("maxvel"), 4);
        add!("vorticity", sh!("vorticity"), 4);
        add!("confine", sh!("confine"), 7);
        add!("viscosity", sh!("viscosity"), 5);
        v
    }
    /// Name of the variant of kernel `base` with the `V_*` `flags` (0 = the plain kernel).
    pub fn variant(&self, base: &'static str, flags: u32) -> &'static str {
        self.names
            .get(&(base, flags))
            .copied()
            .unwrap_or_else(|| panic!("no kernel variant {base} {flags}"))
    }
    pub fn get(&self, n: &str) -> &Kernel {
        self.map.get(n).unwrap_or_else(|| panic!("no kernel {n}"))
    }
}

struct Cached {
    kernel: &'static str,
    page: usize,
    bufs: Vec<Buffer>,
    group: BindGroup,
}

/// Per-module recording context: parameter arena + bind-group cache.
pub struct Ctx<K: KernelSet = Pipes> {
    pub gpu: Arc<Gpu>,
    pub pipes: Arc<K>,
    pages: Vec<Buffer>,
    cpu: Vec<u8>,
    /// What the pages hold on the GPU (every upload goes through `flush`): a range recorded again with the
    /// same bytes (a fixed step's parameters, frame after frame) is not uploaded again.
    uploaded: Vec<u8>,
    /// bytes of `cpu` already uploaded by `flush`
    written: usize,
    cache: HashMap<u64, Vec<Cached>>,
    pub dispatches: usize,
}

impl<K: KernelSet> Ctx<K> {
    pub fn new(gpu: &Arc<Gpu>, pipes: &Arc<K>) -> Ctx<K> {
        Ctx {
            gpu: gpu.clone(),
            pipes: pipes.clone(),
            pages: Vec::new(),
            cpu: Vec::new(),
            uploaded: Vec::new(),
            written: 0,
            cache: HashMap::new(),
            dispatches: 0,
        }
    }
    /// Start a new submission's worth of parameters: what was recorded before is no longer needed (its submit
    /// is done recording). Every dispatch recorded until the next `reset` keeps its own slot.
    pub fn reset(&mut self) {
        self.cpu.clear();
        self.written = 0;
        self.dispatches = 0;
    }
    /// Upload the parameters recorded since the last flush (call before the submit that uses them; any number
    /// of times per submission).
    pub fn flush(&mut self) {
        let end = self.cpu.len();
        let mut at = self.written;
        while at < end {
            let page = at / PAGE_BYTES;
            let stop = end.min((page + 1) * PAGE_BYTES);
            if self.uploaded.get(at..stop) != Some(&self.cpu[at..stop]) {
                self.gpu.queue.write_buffer(
                    &self.pages[page],
                    (at - page * PAGE_BYTES) as u64,
                    &self.cpu[at..stop],
                );
                if self.uploaded.len() < stop {
                    self.uploaded.resize(stop, 0);
                }
                self.uploaded[at..stop].copy_from_slice(&self.cpu[at..stop]);
            }
            at = stop;
        }
        self.written = end;
    }
    /// Bytes of the parameter pages this context holds.
    pub fn arena_bytes(&self) -> u64 {
        (self.pages.len() * PAGE_BYTES) as u64
    }
    /// The slot of the next dispatch: (page, offset in the page), making the page the first time it is needed.
    fn slot(&mut self, p: &Params) -> (usize, u32) {
        let off = self.cpu.len();
        let page = off / PAGE_BYTES;
        if page == self.pages.len() {
            self.pages
                .push(self.gpu.device.create_buffer(&BufferDescriptor {
                    label: Some("nf params page"),
                    size: PAGE_BYTES as u64,
                    usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                }));
        }
        self.cpu.extend_from_slice(bytemuck::bytes_of(p));
        self.cpu.resize(off + SLOT, 0);
        self.dispatches += 1;
        (page, (off - page * PAGE_BYTES) as u32)
    }
    fn group(&mut self, k: &'static str, page: usize, bufs: &[&Buffer]) -> &BindGroup {
        let mut h = std::collections::hash_map::DefaultHasher::new();
        k.hash(&mut h);
        page.hash(&mut h);
        for b in bufs {
            (*b).hash(&mut h);
        }
        let key = h.finish();
        let hit = self.cache.get(&key).and_then(|list| {
            list.iter().position(|c| {
                c.kernel == k
                    && c.page == page
                    && c.bufs.len() == bufs.len()
                    && c.bufs.iter().zip(bufs).all(|(a, b)| a == *b)
            })
        });
        let idx = match hit {
            Some(i) => i,
            None => {
                let kern = self.pipes.kernel(k);
                let mut entries = vec![BindGroupEntry {
                    binding: 0,
                    resource: BindingResource::Buffer(BufferBinding {
                        buffer: &self.pages[page],
                        offset: 0,
                        size: NonZeroU64::new(64),
                    }),
                }];
                for (i, b) in bufs.iter().enumerate() {
                    entries.push(BindGroupEntry {
                        binding: i as u32 + 1,
                        resource: b.as_entire_binding(),
                    });
                }
                let group = self.gpu.device.create_bind_group(&BindGroupDescriptor {
                    label: Some(k),
                    layout: &kern.bgl,
                    entries: &entries,
                });
                let list = self.cache.entry(key).or_default();
                list.push(Cached {
                    kernel: k,
                    page,
                    bufs: bufs.iter().map(|b| (*b).clone()).collect(),
                    group,
                });
                list.len() - 1
            }
        };
        &self.cache[&key][idx].group
    }
}

/// One compute pass; every dispatch gets its own parameter slot.
pub struct Rec<'a, P, K: KernelSet = Pipes> {
    pass: P,
    ctx: &'a mut Ctx<K>,
}

/// Stands for "no pass yet" in [`Rec::new`]'s impl.
pub enum NoPass {}

impl<'a, K: KernelSet> Rec<'a, NoPass, K> {
    /// A compute pass on `enc` recording through `ctx`.
    #[allow(clippy::new_ret_no_self)] // the pass type is the encoder's
    pub fn new<E: Encoder + ?Sized>(
        ctx: &'a mut Ctx<K>,
        enc: &'a mut E,
    ) -> Rec<'a, E::Pass<'a>, K> {
        let pass = enc.begin_compute("nf");
        Rec { pass, ctx }
    }
}

impl<'a, P: ComputeRecorder, K: KernelSet> Rec<'a, P, K> {
    pub fn pipes(&self) -> Arc<K> {
        self.ctx.pipes.clone()
    }
    pub fn dispatch(&mut self, k: &'static str, bufs: &[&Buffer], p: Params, groups: [u32; 3]) {
        self.dispatch_any(k, bufs, p, groups, None)
    }
    /// Dispatch whose workgroup counts are read from `args` (3 u32 at byte `offset`) on the GPU.
    pub fn dispatch_indirect(
        &mut self,
        k: &'static str,
        bufs: &[&Buffer],
        p: Params,
        args: &Buffer,
        offset: u64,
    ) {
        self.dispatch_any(k, bufs, p, [0; 3], Some((args, offset)))
    }
    fn dispatch_any(
        &mut self,
        k: &'static str,
        bufs: &[&Buffer],
        p: Params,
        groups: [u32; 3],
        indirect: Option<(&Buffer, u64)>,
    ) {
        let (page, off) = self.ctx.slot(&p);
        let pipes = self.ctx.pipes.clone();
        let bg = self.ctx.group(k, page, bufs);
        self.pass.set_pipeline(&pipes.kernel(k).pipe);
        self.pass.set_bind_group(0, bg, &[off]);
        match indirect {
            Some((a, o)) => self.pass.dispatch_indirect(a, o),
            None => self.pass.dispatch(groups[0], groups[1], groups[2]),
        }
    }
    pub fn fill(&mut self, buf: &Buffer, count: u32, v: f32) {
        self.dispatch(
            "fill",
            &[buf],
            Params {
                d: [count, 0, 0, 0],
                f: [v, 0.0, 0.0, 0.0],
                ..Default::default()
            },
            groups1(count),
        );
    }
    pub fn copy(&mut self, a: &Buffer, b: &Buffer, count: u32) {
        self.dispatch(
            "copy",
            &[a, b],
            Params {
                d: [count, 0, 0, 0],
                ..Default::default()
            },
            groups1(count),
        );
    }
}

#[cfg(feature = "standalone")]
impl Pipes {
    /// Compiled kernels shared by every module on this device (compiling ~70 pipelines costs ~100s of ms).
    pub fn shared(gpu: &Arc<Gpu>) -> Arc<Pipes> {
        use std::sync::Mutex;
        static CACHE: Mutex<Vec<(usize, Arc<Pipes>)>> = Mutex::new(Vec::new());
        let key = Arc::as_ptr(gpu) as usize;
        let mut c = CACHE.lock().unwrap();
        if let Some((_, p)) = c.iter().find(|(k, _)| *k == key) {
            return p.clone();
        }
        let p = Pipes::new(gpu);
        c.push((key, p.clone()));
        p
    }
}
