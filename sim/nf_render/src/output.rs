//! Tone mapping, PNG and GIF output for the linear HDR RGBA f32 images the renderer produces.

use image::codecs::gif::{GifEncoder, Repeat};
use image::{Delay, Frame, RgbaImage};
use std::fs::File;
use std::path::Path;

/// ACES-like filmic curve (Narkowicz fit) on a linear value, result in [0, 1].
pub fn aces(x: f32) -> f32 {
    let x = x.max(0.0);
    ((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14)).clamp(0.0, 1.0)
}

pub fn srgb_encode(l: f32) -> f32 {
    let l = l.clamp(0.0, 1.0);
    if l <= 0.003_130_8 { 12.92 * l } else { 1.055 * l.powf(1.0 / 2.4) - 0.055 }
}

/// Exposure, ACES, sRGB: one linear channel to a display byte.
pub fn display_byte(v: f32, exposure: f32) -> u8 {
    (srgb_encode(aces(v * exposure)) * 255.0 + 0.5) as u8
}

/// Tone-map a linear HDR RGBA f32 image to RGBA8.
pub fn tonemap_rgba8(hdr: &[f32], exposure: f32) -> Vec<u8> {
    let mut out = Vec::with_capacity(hdr.len());
    for px in hdr.chunks_exact(4) {
        out.push(display_byte(px[0], exposure));
        out.push(display_byte(px[1], exposure));
        out.push(display_byte(px[2], exposure));
        out.push(255);
    }
    out
}

pub fn to_image(hdr: &[f32], width: u32, height: u32, exposure: f32) -> RgbaImage {
    RgbaImage::from_raw(width, height, tonemap_rgba8(hdr, exposure)).expect("image size matches")
}

pub fn save_png(path: impl AsRef<Path>, hdr: &[f32], width: u32, height: u32, exposure: f32) -> Result<(), String> {
    if let Some(dir) = path.as_ref().parent() {
        let _ = std::fs::create_dir_all(dir);
    }
    to_image(hdr, width, height, exposure).save(path.as_ref()).map_err(|e| e.to_string())
}

/// Box downscale by an integer factor.
pub fn downscale(img: &RgbaImage, factor: u32) -> RgbaImage {
    if factor <= 1 {
        return img.clone();
    }
    let (w, h) = (img.width() / factor, img.height() / factor);
    let mut out = RgbaImage::new(w, h);
    for y in 0..h {
        for x in 0..w {
            let mut acc = [0u32; 4];
            for dy in 0..factor {
                for dx in 0..factor {
                    let p = img.get_pixel(x * factor + dx, y * factor + dy);
                    for c in 0..4 {
                        acc[c] += p[c] as u32;
                    }
                }
            }
            let n = factor * factor;
            out.put_pixel(x, y, image::Rgba([(acc[0] / n) as u8, (acc[1] / n) as u8, (acc[2] / n) as u8, 255]));
        }
    }
    out
}

/// A looping GIF. Each frame gets its own NeuQuant palette (`quality`: 1 best/slowest .. 30).
pub struct GifWriter {
    enc: GifEncoder<File>,
    delay_ms: u32,
    downscale: u32,
    exposure: f32,
    frames: u32,
}

impl GifWriter {
    pub fn new(path: impl AsRef<Path>, delay_ms: u32, downscale: u32, quality: i32, exposure: f32) -> Result<Self, String> {
        if let Some(dir) = path.as_ref().parent() {
            let _ = std::fs::create_dir_all(dir);
        }
        let file = File::create(path.as_ref()).map_err(|e| e.to_string())?;
        let mut enc = GifEncoder::new_with_speed(file, quality.clamp(1, 30));
        enc.set_repeat(Repeat::Infinite).map_err(|e| e.to_string())?;
        Ok(Self { enc, delay_ms, downscale: downscale.max(1), exposure, frames: 0 })
    }

    pub fn add_frame_hdr(&mut self, hdr: &[f32], width: u32, height: u32) -> Result<(), String> {
        let img = downscale(&to_image(hdr, width, height, self.exposure), self.downscale);
        let frame = Frame::from_parts(img, 0, 0, Delay::from_numer_denom_ms(self.delay_ms, 1));
        self.enc.encode_frame(frame).map_err(|e| e.to_string())?;
        self.frames += 1;
        Ok(())
    }

    pub fn frames(&self) -> u32 {
        self.frames
    }
}
