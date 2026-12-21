//! SVG to PNG with resvg. Fonts come from the system (Segoe UI / Arial on Windows).

use image::RgbaImage;
use resvg::{tiny_skia, usvg};
use std::sync::{Arc, OnceLock};

static FONTS: OnceLock<Arc<usvg::fontdb::Database>> = OnceLock::new();

pub fn font_db() -> Arc<usvg::fontdb::Database> {
    FONTS
        .get_or_init(|| {
            let mut db = usvg::fontdb::Database::new();
            db.load_system_fonts();
            if db.is_empty() {
                // Headless boxes: try the usual Windows files directly.
                for f in ["segoeui.ttf", "segoeuib.ttf", "segoeuii.ttf", "arial.ttf", "arialbd.ttf", "ariali.ttf"] {
                    let _ = db.load_font_file(format!("C:/Windows/Fonts/{f}"));
                }
            }
            for fam in ["Segoe UI", "Arial", "DejaVu Sans", "Liberation Sans"] {
                if db.faces().any(|f| f.families.iter().any(|(n, _)| n == fam)) {
                    db.set_sans_serif_family(fam);
                    break;
                }
            }
            Arc::new(db)
        })
        .clone()
}

pub fn parse_svg(svg: &str) -> Result<usvg::Tree, String> {
    let opt = usvg::Options { fontdb: font_db(), font_family: "Segoe UI".into(), ..Default::default() };
    usvg::Tree::from_str(svg, &opt).map_err(|e| format!("svg parse: {e}"))
}

pub fn svg_to_pixmap(svg: &str, scale: f32) -> Result<tiny_skia::Pixmap, String> {
    let tree = parse_svg(svg)?;
    let size = tree.size();
    let w = (size.width() * scale).round() as u32;
    let h = (size.height() * scale).round() as u32;
    let mut pm = tiny_skia::Pixmap::new(w, h).ok_or("empty pixmap")?;
    resvg::render(&tree, tiny_skia::Transform::from_scale(scale, scale), &mut pm.as_mut());
    Ok(pm)
}

/// Render at `scale` (2.0 for README-crisp output) to PNG bytes.
pub fn svg_to_png(svg: &str, scale: f32) -> Result<Vec<u8>, String> {
    svg_to_pixmap(svg, scale)?.encode_png().map_err(|e| e.to_string())
}

pub fn svg_to_rgba(svg: &str, scale: f32) -> Result<RgbaImage, String> {
    let pm = svg_to_pixmap(svg, scale)?;
    let mut img = RgbaImage::new(pm.width(), pm.height());
    for (dst, src) in img.pixels_mut().zip(pm.pixels()) {
        let c = src.demultiply();
        *dst = image::Rgba([c.red(), c.green(), c.blue(), c.alpha()]);
    }
    Ok(img)
}
