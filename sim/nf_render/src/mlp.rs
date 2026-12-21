//! The shipped multiple-scattering network: weight layout, `weights.bin` parser and the CPU
//! evaluation (a copy of the plugin's `weights.rs`, kept in sync by the parity test against the
//! shader, `neural_fluids_mlp.wgsl`, which is also copied verbatim into `shaders/mlp.wgsl`).

use bytemuck::{Pod, Zeroable};

pub const MLP_INPUTS: usize = 12;
pub const MLP_NUM_VEC4: usize = 129;
const MAGIC: &[u8; 8] = b"NVMLWGT\0";
const HEADER: usize = 32;

/// The packed weights in WGSL uniform layout: 12 -> 16 -> 16 -> 2, LeakyReLU(0.01), softplus outputs.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct MlpWeights {
    pub w1: [[f32; 4]; 48],
    pub b1: [[f32; 4]; 4],
    pub w2: [[f32; 4]; 64],
    pub b2: [[f32; 4]; 4],
    pub w3: [[f32; 4]; 8],
    pub b3: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<MlpWeights>() == MLP_NUM_VEC4 * 16);

/// The weights shipped with the plugin (`assets/weights.bin`, copied into this crate).
pub const SHIPPED_WEIGHTS: &[u8] = include_bytes!("../assets/weights.bin");

impl MlpWeights {
    pub fn shipped() -> Self {
        Self::from_bytes(SHIPPED_WEIGHTS).expect("shipped weights.bin is valid")
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        if bytes.len() != HEADER + MLP_NUM_VEC4 * 16 {
            return Err(format!("weights.bin has {} bytes, expected {}", bytes.len(), HEADER + MLP_NUM_VEC4 * 16));
        }
        if &bytes[0..8] != MAGIC {
            return Err("bad magic".into());
        }
        let u = |o: usize| u32::from_le_bytes([bytes[o], bytes[o + 1], bytes[o + 2], bytes[o + 3]]);
        if u(8) != 1 || u(12) != 12 || u(16) != 16 || u(20) != 16 || u(24) != 2 || u(28) != MLP_NUM_VEC4 as u32 {
            return Err("architecture mismatch".into());
        }
        let w: Self = bytemuck::pod_read_unaligned(&bytes[HEADER..]);
        if bytemuck::bytes_of(&w).chunks(4).any(|c| !f32::from_le_bytes([c[0], c[1], c[2], c[3]]).is_finite()) {
            return Err("non-finite weight".into());
        }
        Ok(w)
    }

    /// CPU reference evaluation, mirroring the shader exactly (including the output clamp).
    pub fn eval_cpu(&self, input: &[f32; MLP_INPUTS]) -> [f32; 2] {
        let x = [
            [input[0], input[1], input[2], input[3]],
            [input[4], input[5], input[6], input[7]],
            [input[8], input[9], input[10], input[11]],
        ];
        let mut h0 = [0.0f32; 16];
        for j in 0..16 {
            let mut acc = self.b1[j / 4][j % 4];
            for k in 0..3 {
                acc += dot4(self.w1[j * 3 + k], x[k]);
            }
            h0[j] = if acc >= 0.0 { acc } else { acc * 0.01 };
        }
        let mut h1 = [0.0f32; 16];
        for j in 0..16 {
            let mut acc = self.b2[j / 4][j % 4];
            for k in 0..4 {
                acc += dot4(self.w2[j * 4 + k], [h0[k * 4], h0[k * 4 + 1], h0[k * 4 + 2], h0[k * 4 + 3]]);
            }
            h1[j] = if acc >= 0.0 { acc } else { acc * 0.01 };
        }
        let mut out = [self.b3[0], self.b3[1]];
        for j in 0..2 {
            for k in 0..4 {
                out[j] += dot4(self.w3[j * 4 + k], [h1[k * 4], h1[k * 4 + 1], h1[k * 4 + 2], h1[k * 4 + 3]]);
            }
        }
        [nonneg(softplus(out[0])), nonneg(softplus(out[1]))]
    }
}

fn dot4(a: [f32; 4], b: [f32; 4]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3]
}
fn nonneg(v: f32) -> f32 {
    if v > 0.0 { v.min(64.0) } else { 0.0 }
}
fn softplus(v: f32) -> f32 {
    let av = v.abs().min(60.0);
    (if v > 0.0 { v } else { 0.0 }) + (1.0 + (-av).exp()).ln()
}
