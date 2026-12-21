//! Contact sheet (tiled, labelled frames) and GIF assembly.

use crate::axis::PAD;
use crate::render::svg_to_rgba;
use crate::svg::*;
use crate::theme::Theme;
use image::{imageops, RgbaImage};

pub struct SheetFrame {
    pub image: RgbaImage,
    pub label: String,
}

pub struct ContactSheet {
    pub title: String,
    pub columns: usize,
    /// Width of one tile in output pixels.
    pub cell_width: u32,
    pub gap: u32,
    pub frames: Vec<SheetFrame>,
}

impl ContactSheet {
    pub fn new(title: &str, columns: usize, cell_width: u32) -> Self {
        ContactSheet { title: title.into(), columns: columns.max(1), cell_width, gap: 14, frames: vec![] }
    }
    pub fn push(&mut self, image: RgbaImage, label: &str) {
        self.frames.push(SheetFrame { image, label: label.into() });
    }
    /// Load PNG/GIF-first-frame files; the label is the file stem.
    pub fn push_file(&mut self, path: &std::path::Path) -> Result<(), String> {
        let img = image::open(path).map_err(|e| format!("{}: {e}", path.display()))?.to_rgba8();
        let label = path.file_stem().map(|s| s.to_string_lossy().to_string()).unwrap_or_default();
        self.push(img, &label);
        Ok(())
    }

    /// Render at 1:1 pixel scale (the sheet is already as large as its frames).
    pub fn render(&self, th: &Theme) -> Result<RgbaImage, String> {
        let cw = self.cell_width as f64;
        let gap = self.gap as f64;
        let n = self.frames.len();
        let cols = self.columns.min(n.max(1));
        let rows = (n + cols - 1) / cols.max(1);
        // tile height = tallest scaled frame in the row
        let scaled: Vec<(u32, u32)> = self
            .frames
            .iter()
            .map(|f| {
                let h = (f.image.height() as f64 * cw / f.image.width().max(1) as f64).round().max(1.0) as u32;
                (self.cell_width, h)
            })
            .collect();
        let row_h: Vec<f64> = (0..rows).map(|r| (r * cols..((r + 1) * cols).min(n)).map(|i| scaled[i].1 as f64).fold(0.0, f64::max)).collect();
        let head = if self.title.is_empty() { PAD } else { 56.0 };
        let label_h = 26.0;
        let width = PAD * 2.0 + cols as f64 * cw + (cols as f64 - 1.0) * gap;
        let height = head + row_h.iter().map(|h| h + label_h + gap).sum::<f64>() + PAD - gap;
        let mut svg = Svg::new(width, height, th.bg);
        if !self.title.is_empty() {
            svg.text(PAD, 36.0, &self.title, &TextStyle::new(21.0, th.text).bold());
        }
        let mut pos = vec![];
        let mut y = head;
        for r in 0..rows {
            for c in 0..cols {
                let i = r * cols + c;
                if i >= n {
                    break;
                }
                let x = PAD + c as f64 * (cw + gap);
                svg.rect(x, y, cw, row_h[r], th.grid_minor);
                pos.push((x, y + (row_h[r] - scaled[i].1 as f64) / 2.0));
                svg.text(x, y + row_h[r] + 18.0, &self.frames[i].label, &TextStyle::new(13.0, th.text));
            }
            y += row_h[r] + label_h + gap;
        }
        let mut canvas = svg_to_rgba(&svg.finish(), 1.0)?;
        for (i, f) in self.frames.iter().enumerate() {
            let t = imageops::resize(&f.image, scaled[i].0, scaled[i].1, imageops::FilterType::Lanczos3);
            imageops::overlay(&mut canvas, &t, pos[i].0.round() as i64, pos[i].1.round() as i64);
        }
        Ok(canvas)
    }
}

pub struct GifOptions {
    pub delay_ms: u32,
    /// `None` loops forever, `Some(n)` plays n times.
    pub repeat: Option<u16>,
    /// 1 = best palette quality (slow) .. 30 = fastest.
    pub speed: i32,
}

impl Default for GifOptions {
    fn default() -> Self {
        GifOptions { delay_ms: 40, repeat: None, speed: 5 }
    }
}

/// Encode equally sized frames to a GIF byte vector.
pub fn gif_from_frames(frames: &[RgbaImage], opt: &GifOptions) -> Result<Vec<u8>, String> {
    use image::codecs::gif::{GifEncoder, Repeat};
    use image::{Delay, Frame};
    let first = frames.first().ok_or("no frames")?;
    let mut out = Vec::new();
    {
        let mut enc = GifEncoder::new_with_speed(&mut out, opt.speed.clamp(1, 30));
        enc.set_repeat(match opt.repeat {
            None => Repeat::Infinite,
            Some(n) => Repeat::Finite(n),
        })
        .map_err(|e| e.to_string())?;
        for f in frames {
            if f.dimensions() != first.dimensions() {
                return Err("frames differ in size".into());
            }
            let frame = Frame::from_parts(f.clone(), 0, 0, Delay::from_numer_denom_ms(opt.delay_ms, 1));
            enc.encode_frame(frame).map_err(|e| e.to_string())?;
        }
    }
    Ok(out)
}
