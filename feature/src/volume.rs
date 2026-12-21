//! Density volumes: R8 data, its mip chain and the `NVVOL001` container
//! (`.vol`) that `neural-volumetric-renderer` writes.

/// A density volume stored as R8 (0..=255 -> 0.0..=1.0), ready for upload as
/// `R8Unorm` textures.
#[derive(Clone, Debug)]
pub struct VolumeData {
    pub name: String,
    pub dims: [u32; 3],
    pub data: Vec<u8>,
}

impl VolumeData {
    pub fn from_density(name: impl Into<String>, dims: [u32; 3], density: &[f32]) -> Self {
        assert_eq!(
            density.len(),
            (dims[0] * dims[1] * dims[2]) as usize,
            "density length does not match dims"
        );
        let data = density
            .iter()
            .map(|&d| (d.clamp(0.0, 1.0) * 255.0).round() as u8)
            .collect();
        Self {
            name: name.into(),
            dims,
            data,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MipMode {
    Average,
    Max,
}

/// Build a full mip chain of R8 bytes. Level 0 is the base data. Every next
/// level halves each dimension (floor, minimum 1) using a box average or a box
/// maximum over the covered source region.
pub fn build_mip_bytes(dims: [u32; 3], base: &[u8], mode: MipMode) -> Vec<Vec<u8>> {
    let dims_us = [dims[0] as usize, dims[1] as usize, dims[2] as usize];
    assert_eq!(base.len(), dims_us[0] * dims_us[1] * dims_us[2]);
    let mut levels = vec![base.to_vec()];
    let mut cur = dims_us;
    while cur != [1, 1, 1] {
        let next = [
            (cur[0] / 2).max(1),
            (cur[1] / 2).max(1),
            (cur[2] / 2).max(1),
        ];
        let prev = levels.last().expect("at least base level");
        let mut out = Vec::with_capacity(next[0] * next[1] * next[2]);
        let cdx = cur[0];
        let cdy = cur[1];
        for z in 0..next[2] {
            let z0 = (z * cur[2] / next[2]).min(cur[2] - 1);
            let z1 = (((z + 1) * cur[2] + next[2] - 1) / next[2]).clamp(z0 + 1, cur[2]);
            for y in 0..next[1] {
                let y0 = (y * cur[1] / next[1]).min(cur[1] - 1);
                let y1 = (((y + 1) * cur[1] + next[1] - 1) / next[1]).clamp(y0 + 1, cur[1]);
                for x in 0..next[0] {
                    let x0 = (x * cur[0] / next[0]).min(cur[0] - 1);
                    let x1 = (((x + 1) * cur[0] + next[0] - 1) / next[0]).clamp(x0 + 1, cur[0]);
                    let mut sum = 0u32;
                    let mut count = 0u32;
                    let mut mx = 0u8;
                    for zz in z0..z1 {
                        for yy in y0..y1 {
                            let row = (zz * cdx * cdy + yy * cdx) as usize;
                            for xx in x0..x1 {
                                let v = prev[row + xx];
                                sum += v as u32;
                                count += 1;
                                mx = mx.max(v);
                            }
                        }
                    }
                    let v = match mode {
                        MipMode::Average => ((sum as f32 / count.max(1) as f32).round()) as u8,
                        MipMode::Max => mx,
                    };
                    out.push(v);
                }
            }
        }
        levels.push(out);
        cur = next;
    }
    levels
}

pub const VOL_MAGIC: &[u8; 8] = b"NVVOL001";
pub const VOL_VERSION: u32 = 1;
const VOL_HEADER_SIZE: usize = 32;
const VOL_ENTRY_SIZE: usize = 64;

pub fn parse_vol_bytes(bytes: &[u8]) -> Result<Vec<VolumeData>, String> {
    if bytes.len() < VOL_HEADER_SIZE {
        return Err("sample.vol too short".to_string());
    }
    if &bytes[0..8] != VOL_MAGIC {
        return Err("sample.vol has a bad magic header".to_string());
    }
    let version = get_u32(bytes, 8)?;
    if version != VOL_VERSION {
        return Err(format!(
            "unsupported sample.vol version {version}, expected {VOL_VERSION}"
        ));
    }
    let count = get_u32(bytes, 12)? as usize;
    if count == 0 || count > 256 {
        return Err(format!("invalid volume count {count} in sample.vol"));
    }
    let entries_end = VOL_HEADER_SIZE + count * VOL_ENTRY_SIZE;
    if bytes.len() < entries_end {
        return Err("sample.vol directory is truncated".to_string());
    }
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let base = VOL_HEADER_SIZE + i * VOL_ENTRY_SIZE;
        let name_slice = &bytes[base..base + 32];
        let name_len = name_slice.iter().position(|&b| b == 0).unwrap_or(32);
        let name = String::from_utf8_lossy(&name_slice[..name_len]).into_owned();
        let dx = get_u32(bytes, base + 32)?;
        let dy = get_u32(bytes, base + 36)?;
        let dz = get_u32(bytes, base + 40)?;
        if dx == 0 || dy == 0 || dz == 0 {
            return Err(format!("volume '{name}' has a zero dimension"));
        }
        let offset = get_u64(bytes, base + 44)? as usize;
        let size = get_u64(bytes, base + 52)? as usize;
        let expected = (dx as usize)
            .checked_mul(dy as usize)
            .and_then(|v| v.checked_mul(dz as usize))
            .ok_or_else(|| format!("volume '{name}' dimensions overflow"))?;
        if size != expected {
            return Err(format!(
                "volume '{name}' size {size} does not match dims {dx}x{dy}x{dz}"
            ));
        }
        let end = offset
            .checked_add(size)
            .ok_or_else(|| format!("volume '{name}' data range overflows"))?;
        if end > bytes.len() {
            return Err(format!("volume '{name}' data is out of bounds"));
        }
        out.push(VolumeData {
            name,
            dims: [dx, dy, dz],
            data: bytes[offset..end].to_vec(),
        });
    }
    Ok(out)
}

// Small byte helpers

fn get_u32(bytes: &[u8], off: usize) -> Result<u32, String> {
    let sl = bytes
        .get(off..off + 4)
        .ok_or_else(|| "unexpected end of file".to_string())?;
    Ok(u32::from_le_bytes([sl[0], sl[1], sl[2], sl[3]]))
}

fn get_u64(bytes: &[u8], off: usize) -> Result<u64, String> {
    let sl = bytes
        .get(off..off + 8)
        .ok_or_else(|| "unexpected end of file".to_string())?;
    let mut a = [0u8; 8];
    a.copy_from_slice(sl);
    Ok(u64::from_le_bytes(a))
}
