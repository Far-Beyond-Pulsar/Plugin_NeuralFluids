//! Slice images of a `FluidSystem` for visual checks (PNG, small colour ramps, no dependency on the renderer).
use crate::fluid::FluidSystem;
use crate::mac::SOLID;

pub struct Img {
    pub w: usize,
    pub h: usize,
    pub px: Vec<[u8; 3]>,
}

fn ramp(t: f32) -> [u8; 3] {
    // dark purple -> red -> orange -> pale yellow
    let stops: [[f32; 3]; 5] = [
        [0.0, 0.0, 0.02],
        [0.30, 0.06, 0.40],
        [0.80, 0.22, 0.25],
        [0.98, 0.60, 0.05],
        [0.99, 0.98, 0.65],
    ];
    let t = t.clamp(0.0, 1.0) * 4.0;
    let i = (t.floor() as usize).min(3);
    let f = t - i as f32;
    let mut o = [0u8; 3];
    for k in 0..3 {
        o[k] = ((stops[i][k] * (1.0 - f) + stops[i + 1][k] * f) * 255.0) as u8;
    }
    o
}

/// Which plane: axis 2 = xy plane at z index, axis 1 = xz plane at y index, axis 0 = yz plane at x index.
fn plane(
    dims: [usize; 3],
    axis: usize,
    idx: usize,
) -> (usize, usize, Box<dyn Fn(usize, usize) -> usize>) {
    let [nx, ny, nz] = dims;
    match axis {
        2 => (nx, ny, Box::new(move |a, b| a + nx * (b + ny * idx))),
        1 => (nx, nz, Box::new(move |a, b| a + nx * (idx + ny * b))),
        _ => (ny, nz, Box::new(move |a, b| idx + nx * (a + ny * b))),
    }
}

/// Species slice: species colours weighted by fraction on a dark background, solid cells grey.
pub fn species_slice(s: &FluidSystem, axis: usize, idx: usize, gain: f32) -> Img {
    let d = s.cfg.dims.map(|x| x as usize);
    let c = s.read_species();
    let lab = s.read_labels();
    let (w, h, at) = plane(d, axis, idx);
    let mut px = vec![[0u8; 3]; w * h];
    for b in 0..h {
        for a in 0..w {
            let i = at(a, b);
            let o = (h - 1 - b) * w + a; // y (or z) up
            if lab[i] == SOLID {
                px[o] = [90, 90, 100];
                continue;
            }
            let mut rgb = [0.02f32, 0.03f32, 0.06f32];
            for k in 0..s.cfg.species.len() {
                let col = s.cfg.species[k].colour;
                let f = (c[i][k] * gain).min(1.0);
                for q in 0..3 {
                    rgb[q] = rgb[q] * (1.0 - f) + col[q] * f;
                }
            }
            px[o] = [
                (rgb[0] * 255.0) as u8,
                (rgb[1] * 255.0) as u8,
                (rgb[2] * 255.0) as u8,
            ];
        }
    }
    Img { w, h, px }
}

pub fn speed_slice(s: &FluidSystem, axis: usize, idx: usize, vmax: f32) -> Img {
    let d = s.cfg.dims.map(|x| x as usize);
    let sp = s.speed_field();
    let lab = s.read_labels();
    let (w, h, at) = plane(d, axis, idx);
    let mut px = vec![[0u8; 3]; w * h];
    for b in 0..h {
        for a in 0..w {
            let i = at(a, b);
            px[(h - 1 - b) * w + a] = if lab[i] == SOLID {
                [90, 90, 100]
            } else {
                ramp(sp[i] / vmax)
            };
        }
    }
    Img { w, h, px }
}

/// Rows of panels (left to right), nearest-neighbour upscaled by `scale`, 2 px gaps.
// A real path from a headless tool, never a project file (Pulsar: architecture/std-fs-allowed.txt).
#[expect(clippy::disallowed_methods)]
pub fn save_rows(
    path: &std::path::Path,
    rows: &[Vec<Img>],
    scale: usize,
) -> Result<(), image::ImageError> {
    let gap = 2;
    let row_w: Vec<usize> = rows
        .iter()
        .map(|r| r.iter().map(|i| i.w * scale + gap).sum::<usize>())
        .collect();
    let row_h: Vec<usize> = rows
        .iter()
        .map(|r| r.iter().map(|i| i.h * scale).max().unwrap_or(0) + gap)
        .collect();
    let (w, h) = (*row_w.iter().max().unwrap(), row_h.iter().sum::<usize>());
    let mut out = image::RgbImage::from_pixel(w as u32, h as u32, image::Rgb([30, 30, 30]));
    let mut y0 = 0;
    for (r, row) in rows.iter().enumerate() {
        let mut x0 = 0;
        for im in row {
            for y in 0..im.h * scale {
                for x in 0..im.w * scale {
                    out.put_pixel(
                        (x0 + x) as u32,
                        (y0 + y) as u32,
                        image::Rgb(im.px[(y / scale) * im.w + x / scale]),
                    );
                }
            }
            x0 += im.w * scale + gap;
        }
        y0 += row_h[r];
    }
    if let Some(p) = path.parent() {
        let _ = std::fs::create_dir_all(p);
    }
    out.save(path)
}
