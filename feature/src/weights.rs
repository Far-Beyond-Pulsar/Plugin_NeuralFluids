//! The frozen multiple-scattering network: its packed layout, the `weights.bin`
//! format and the CPU evaluation the shader (`neural_fluids_mlp.wgsl`) mirrors.
//! Trained offline (`neural-volumetric-renderer`, crate `train`); shipped as
//! `assets/weights.bin`.

use bytemuck::{Pod, Zeroable};

pub const MLP_INPUTS: usize = 12;
pub const MLP_HIDDEN: usize = 16;
pub const MLP_OUTPUTS: usize = 2;
/// `vec4`s in the packed weights.
pub const MLP_NUM_VEC4: usize = 129;

// ---------------------------------------------------------------------------
// Frozen MLP weights
// ---------------------------------------------------------------------------

/// Frozen MLP weights in WGSL uniform `vec4<f32>` layout.
///
/// Topology: 12 -> 16 (LeakyReLU 0.01) -> 16 (LeakyReLU 0.01) -> 2.
/// Every matrix row is stored as the minimum number of `vec4` blocks.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct MlpWeights {
    /// W1: 16 rows, 3 vec4 blocks per row (12 inputs padded to 12).
    pub w1: [[f32; 4]; 48],
    /// b1: 16 biases in 4 vec4 blocks.
    pub b1: [[f32; 4]; 4],
    /// W2: 16 rows, 4 vec4 blocks per row.
    pub w2: [[f32; 4]; 64],
    /// b2: 16 biases in 4 vec4 blocks.
    pub b2: [[f32; 4]; 4],
    /// W3: 2 rows, 4 vec4 blocks per row.
    pub w3: [[f32; 4]; 8],
    /// b3: 2 biases in one vec4 (zw unused).
    pub b3: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<MlpWeights>() == MLP_NUM_VEC4 * 16);

pub const WEIGHTS_MAGIC: &[u8; 8] = b"NVMLWGT\0";
pub const WEIGHTS_VERSION: u32 = 1;
pub const WEIGHTS_HEADER_SIZE: usize = 32;

impl MlpWeights {
    /// Pack plain row-major f32 layers into the vec4-aligned uniform layout.
    pub fn from_layers(
        w1: &[f32; 16 * 12],
        b1: &[f32; 16],
        w2: &[f32; 16 * 16],
        b2: &[f32; 16],
        w3: &[f32; 2 * 16],
        b3: &[f32; 2],
    ) -> Self {
        let mut out = Self::zeroed();
        for j in 0..16 {
            for k in 0..3 {
                for c in 0..4 {
                    out.w1[j * 3 + k][c] = w1[j * 12 + k * 4 + c];
                }
            }
            out.b1[j / 4][j % 4] = b1[j];
            for k in 0..4 {
                for c in 0..4 {
                    out.w2[j * 4 + k][c] = w2[j * 16 + k * 4 + c];
                }
            }
            out.b2[j / 4][j % 4] = b2[j];
        }
        for j in 0..2 {
            for k in 0..4 {
                for c in 0..4 {
                    out.w3[j * 4 + k][c] = w3[j * 16 + k * 4 + c];
                }
            }
            out.b3[j] = b3[j];
        }
        out
    }

    /// Unpack into plain row-major layers (useful for inspection and tests).
    #[allow(clippy::type_complexity)]
    pub fn to_layers(
        &self,
    ) -> (
        [f32; 16 * 12],
        [f32; 16],
        [f32; 16 * 16],
        [f32; 16],
        [f32; 2 * 16],
        [f32; 2],
    ) {
        let mut w1 = [0.0f32; 16 * 12];
        let mut b1 = [0.0f32; 16];
        let mut w2 = [0.0f32; 16 * 16];
        let mut b2 = [0.0f32; 16];
        let mut w3 = [0.0f32; 2 * 16];
        let mut b3 = [0.0f32; 2];
        for j in 0..16 {
            for k in 0..3 {
                for c in 0..4 {
                    w1[j * 12 + k * 4 + c] = self.w1[j * 3 + k][c];
                }
            }
            b1[j] = self.b1[j / 4][j % 4];
            for k in 0..4 {
                for c in 0..4 {
                    w2[j * 16 + k * 4 + c] = self.w2[j * 4 + k][c];
                }
            }
            b2[j] = self.b2[j / 4][j % 4];
        }
        for j in 0..2 {
            for k in 0..4 {
                for c in 0..4 {
                    w3[j * 16 + k * 4 + c] = self.w3[j * 4 + k][c];
                }
            }
            b3[j] = self.b3[j];
        }
        (w1, b1, w2, b2, w3, b3)
    }

    /// CPU reference evaluation. Mirrors the WGSL evaluator exactly, including
    /// LeakyReLU(0.01) and the softplus non-negative output constraint.
    pub fn eval_cpu(&self, input: &[f32; MLP_INPUTS]) -> [f32; MLP_OUTPUTS] {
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
                let block = [h0[k * 4], h0[k * 4 + 1], h0[k * 4 + 2], h0[k * 4 + 3]];
                acc += dot4(self.w2[j * 4 + k], block);
            }
            h1[j] = if acc >= 0.0 { acc } else { acc * 0.01 };
        }
        let mut out = [self.b3[0], self.b3[1]];
        for j in 0..2 {
            for k in 0..4 {
                let block = [h1[k * 4], h1[k * 4 + 1], h1[k * 4 + 2], h1[k * 4 + 3]];
                out[j] += dot4(self.w3[j * 4 + k], block);
            }
        }
        [safe_nonneg(softplus(out[0])), safe_nonneg(softplus(out[1]))]
    }

    /// Serialize with the `NVMLWGT\0` magic header and version.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut bytes = Vec::with_capacity(WEIGHTS_HEADER_SIZE + MLP_NUM_VEC4 * 16);
        bytes.extend_from_slice(WEIGHTS_MAGIC);
        put_u32(&mut bytes, WEIGHTS_VERSION);
        put_u32(&mut bytes, MLP_INPUTS as u32);
        put_u32(&mut bytes, MLP_HIDDEN as u32);
        put_u32(&mut bytes, MLP_HIDDEN as u32);
        put_u32(&mut bytes, MLP_OUTPUTS as u32);
        put_u32(&mut bytes, MLP_NUM_VEC4 as u32);
        bytes.extend_from_slice(bytemuck::bytes_of(self));
        bytes
    }

    /// Parse and validate a `weights.bin` buffer.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        if bytes.len() < WEIGHTS_HEADER_SIZE {
            return Err(format!(
                "weights.bin too short: {} bytes, expected at least {}",
                bytes.len(),
                WEIGHTS_HEADER_SIZE
            ));
        }
        if &bytes[0..8] != WEIGHTS_MAGIC {
            return Err("weights.bin has a bad magic header".to_string());
        }
        let version = get_u32(bytes, 8)?;
        if version != WEIGHTS_VERSION {
            return Err(format!(
                "unsupported weights.bin version {version}, expected {WEIGHTS_VERSION}"
            ));
        }
        let inputs = get_u32(bytes, 12)? as usize;
        let h1 = get_u32(bytes, 16)? as usize;
        let h2 = get_u32(bytes, 20)? as usize;
        let outputs = get_u32(bytes, 24)? as usize;
        let vec4s = get_u32(bytes, 28)? as usize;
        if inputs != MLP_INPUTS
            || h1 != MLP_HIDDEN
            || h2 != MLP_HIDDEN
            || outputs != MLP_OUTPUTS
            || vec4s != MLP_NUM_VEC4
        {
            return Err(format!(
                "weights.bin architecture mismatch: got {inputs}->{h1}->{h2}->{outputs}, {vec4s} vec4 blocks"
            ));
        }
        let payload = &bytes[WEIGHTS_HEADER_SIZE..];
        if payload.len() != MLP_NUM_VEC4 * 16 {
            return Err(format!(
                "weights.bin payload size {} does not match {} bytes",
                payload.len(),
                MLP_NUM_VEC4 * 16
            ));
        }
        let weights: Self = bytemuck::pod_read_unaligned(payload);
        for (i, v) in bytemuck::cast_slice::<Self, f32>(&[weights])
            .iter()
            .enumerate()
        {
            if !v.is_finite() {
                return Err(format!(
                    "weights.bin contains a non-finite value at float {i}"
                ));
            }
        }
        Ok(weights)
    }
}

fn dot4(a: [f32; 4], b: [f32; 4]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3]
}

/// Maps non-finite, negative or huge outputs to a safe non-negative scalar.
#[inline]
pub fn safe_nonneg(v: f32) -> f32 {
    if v > 0.0 {
        v.min(64.0)
    } else {
        0.0
    }
}

/// Numerically safe softplus `log(1 + exp(v))`. Always positive for finite v.
/// Mirrored in the WGSL evaluator so training and rendering match.
#[inline]
pub fn softplus(v: f32) -> f32 {
    let av = v.abs().min(60.0);
    let base = if v > 0.0 { v } else { 0.0 };
    base + (1.0 + (-av).exp()).ln()
}

fn put_u32(buf: &mut Vec<u8>, v: u32) {
    buf.extend_from_slice(&v.to_le_bytes());
}

fn get_u32(bytes: &[u8], off: usize) -> Result<u32, String> {
    let sl = bytes
        .get(off..off + 4)
        .ok_or_else(|| "unexpected end of file".to_string())?;
    Ok(u32::from_le_bytes([sl[0], sl[1], sl[2], sl[3]]))
}
