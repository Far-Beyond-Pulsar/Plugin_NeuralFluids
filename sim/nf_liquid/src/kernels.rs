//! The liquid's own kernels: one WGSL file split into sections (`// @kernel NAME NBUF`), each compiled with
//! `nf_solver::kernels::make_kernel` (uniform with dynamic offset + NBUF storage buffers). Recording goes
//! through the solver's `Ctx` / `Rec` (paged parameter arena, bind-group cache), so one submission may hold any
//! number of liquid steps.
use nf_core::Gpu;
use nf_solver::kernels::{make_kernel, with_prelude, Kernel, KernelSet};
use std::collections::HashMap;
use std::sync::Arc;

pub use nf_solver::kernels::{groups3, Params};

/// The liquid's recording context and pass recorder (the solver's, over the liquid's kernels).
pub type Ctx = nf_solver::kernels::Ctx<Pipes>;
pub type Rec<'a, P> = nf_solver::kernels::Rec<'a, P, Pipes>;

pub struct Pipes {
    map: HashMap<String, Kernel>,
}

impl KernelSet for Pipes {
    fn kernel(&self, name: &str) -> &Kernel {
        self.get(name)
    }
}

const SOURCE: &str = include_str!("../shaders/liquid.wgsl");

/// The common section, the snippets by name and the kernels `(name, buffers, body)` of the source.
type Sections = (
    String,
    HashMap<String, String>,
    Vec<(String, usize, String)>,
);

fn sections(src: &str) -> Sections {
    let mut common = String::new();
    let mut snippets: HashMap<String, String> = HashMap::new();
    let mut kernels: Vec<(String, usize, String)> = Vec::new();
    enum Cur {
        None,
        Common,
        Snip(String),
        Kern(usize),
    }
    let mut cur = Cur::None;
    for line in src.lines() {
        if line.starts_with("// @common") {
            cur = Cur::Common;
            continue;
        }
        if let Some(r) = line.strip_prefix("// @snippet ") {
            snippets.insert(r.trim().to_string(), String::new());
            cur = Cur::Snip(r.trim().to_string());
            continue;
        }
        if let Some(r) = line.strip_prefix("// @kernel ") {
            let mut it = r.split_whitespace();
            let name = it.next().unwrap().to_string();
            let nbuf: usize = it.next().unwrap().parse().unwrap();
            kernels.push((name, nbuf, String::new()));
            cur = Cur::Kern(kernels.len() - 1);
            continue;
        }
        let target: Option<&mut String> = match &cur {
            Cur::None => None,
            Cur::Common => Some(&mut common),
            Cur::Snip(n) => snippets.get_mut(n),
            Cur::Kern(i) => Some(&mut kernels[*i].2),
        };
        if let Some(t) = target {
            t.push_str(line);
            t.push('\n');
        }
    }
    (common, snippets, kernels)
}

fn expand(body: &str, snippets: &HashMap<String, String>) -> String {
    let mut out = String::new();
    for line in body.lines() {
        if line.trim() == "// SDF" {
            out.push_str(nf_solver::kernels::COLLIDER_QUERY_WGSL);
            out.push_str(&snippets["sdf"]);
        } else if let Some(r) = line.trim().strip_prefix("// SAMP ") {
            let mut it = r.split_whitespace();
            let (name, arr, comp) = (it.next().unwrap(), it.next().unwrap(), it.next().unwrap());
            out.push_str(
                &snippets["samp"]
                    .replace("SN_NAME", name)
                    .replace("SN_ARR", arr)
                    .replace("SN_COMP", comp),
            );
        } else {
            out.push_str(line);
            out.push('\n');
        }
    }
    out
}

impl Pipes {
    pub fn new(gpu: &Gpu) -> Arc<Pipes> {
        Self::build(&gpu.device)
    }
    /// Compile every liquid kernel on `device` (an engine builds them off its frame).
    pub fn build(device: &wgpu::Device) -> Arc<Pipes> {
        let mut map = HashMap::new();
        for (name, nbuf, src) in Self::sources() {
            let k = make_kernel(device, &name, &src, nbuf);
            map.insert(name, k);
        }
        Arc::new(Pipes { map })
    }
    /// The assembled source of every kernel [`Pipes::build`] compiles: `(name, buffers, WGSL)`.
    pub fn sources() -> Vec<(String, usize, String)> {
        let (common, snippets, kernels) = sections(SOURCE);
        kernels
            .into_iter()
            .map(|(name, nbuf, body)| {
                // the solver's collider record (one definition) after the common section
                let src = format!(
                    "{common}\n{}\n{}",
                    nf_solver::kernels::COLLIDER_WGSL,
                    expand(&body, &snippets)
                );
                (name, nbuf, with_prelude(src))
            })
            .collect()
    }
    pub fn get(&self, n: &str) -> &Kernel {
        self.map.get(n).unwrap_or_else(|| panic!("no kernel {n}"))
    }
}

/// 2D grid of workgroups (64 threads each) covering `n` particles; the kernels index `x + y * nwg.x * 64`.
pub fn pgroups(n: u32) -> [u32; 3] {
    let g = n.div_ceil(64).max(1);
    let gx = g.min(32768);
    [gx, g.div_ceil(gx), 1]
}
