//! Heatmap with value text in the cells and a colour bar.

use crate::axis::*;
use crate::svg::*;
use crate::theme::*;
use crate::ticks::format_sig;

#[derive(Clone, Debug)]
pub struct Heatmap {
    pub title: String,
    pub subtitle: String,
    pub x_label: String,
    pub y_label: String,
    pub cols: Vec<String>,
    pub rows: Vec<String>,
    /// `values[row][col]`, `None` = missing.
    pub values: Vec<Vec<Option<f64>>>,
    pub log_color: bool,
    /// Shown after the colour bar's end values.
    pub unit: String,
    pub width: f64,
    pub height: f64,
}

impl Default for Heatmap {
    fn default() -> Self {
        Heatmap {
            title: String::new(),
            subtitle: String::new(),
            x_label: String::new(),
            y_label: String::new(),
            cols: vec![],
            rows: vec![],
            values: vec![],
            log_color: false,
            unit: String::new(),
            width: 960.0,
            height: 540.0,
        }
    }
}

impl Heatmap {
    pub fn to_svg(&self, th: &Theme) -> String {
        let mut svg = Svg::new(self.width, self.height, th.bg);
        let hb = draw_header(&mut svg, th, &self.title, &self.subtitle);
        let all: Vec<f64> = self.values.iter().flatten().flatten().cloned().filter(|v| v.is_finite() && (!self.log_color || *v > 0.0)).collect();
        let (lo, hi) = all.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), v| (a.min(*v), b.max(*v)));
        let (lo, hi) = if lo.is_finite() { (lo, if hi > lo { hi } else { lo + 1.0 }) } else { (0.0, 1.0) };
        let norm = |v: f64| if self.log_color { (v.ln() - lo.ln()) / (hi.ln() - lo.ln()) } else { (v - lo) / (hi - lo) };

        let row_w = self.rows.iter().map(|r| text_width(r, 12.5, false)).fold(0.0, f64::max);
        let x0 = (PAD + row_w + 14.0).max(60.0);
        let x1 = self.width - PAD - 105.0;
        let y0 = hb + 30.0;
        let y1 = self.height - 40.0 - if self.x_label.is_empty() { 0.0 } else { 22.0 };
        let cw = (x1 - x0) / self.cols.len().max(1) as f64;
        let ch = (y1 - y0) / self.rows.len().max(1) as f64;
        if !self.y_label.is_empty() {
            svg.text(PAD, y0 - 12.0, &self.y_label, &TextStyle::new(LABEL_SIZE, th.text));
        }
        for (c, name) in self.cols.iter().enumerate() {
            svg.text(x0 + cw * (c as f64 + 0.5), y1 + 20.0, name, &TextStyle::new(12.5, th.text).anchor(Anchor::Middle));
        }
        if !self.x_label.is_empty() {
            svg.text((x0 + x1) / 2.0, y1 + 44.0, &self.x_label, &TextStyle::new(LABEL_SIZE, th.text).anchor(Anchor::Middle));
        }
        for (r, name) in self.rows.iter().enumerate() {
            let cy = y0 + ch * (r as f64 + 0.5);
            svg.text(x0 - 10.0, cy + 4.3, name, &TextStyle::new(12.5, th.text).anchor(Anchor::End));
            for c in 0..self.cols.len() {
                let v = self.values.get(r).and_then(|row| row.get(c)).cloned().flatten();
                let (x, y) = (x0 + cw * c as f64, y0 + ch * r as f64);
                match v.filter(|v| v.is_finite() && (!self.log_color || *v > 0.0)) {
                    Some(v) => {
                        let col = ramp(&VIRIDIS, norm(v));
                        svg.rect_ex(x, y, cw, ch, &col, &format!("stroke=\"{}\" stroke-width=\"2\"", th.bg));
                        svg.text(x + cw / 2.0, y + ch / 2.0 + 4.5, &format_sig(v), &TextStyle::new(13.0, th.text_on(&col)).bold().anchor(Anchor::Middle));
                    }
                    None => {
                        svg.rect_ex(x, y, cw, ch, th.grid_minor, &format!("stroke=\"{}\" stroke-width=\"2\"", th.bg));
                        svg.text(x + cw / 2.0, y + ch / 2.0 + 4.5, "\u{2013}", &TextStyle::new(13.0, th.muted).anchor(Anchor::Middle));
                    }
                }
            }
        }
        // colour bar
        let bx = x1 + 22.0;
        let stops: String = (0..=10)
            .map(|i| format!("<stop offset=\"{}\" stop-color=\"{}\"/>", n(i as f64 / 10.0), ramp(&VIRIDIS, 1.0 - i as f64 / 10.0)))
            .collect();
        svg.def(&format!("<linearGradient id=\"cb\" x1=\"0\" y1=\"0\" x2=\"0\" y2=\"1\">{stops}</linearGradient>\n"));
        svg.rect_ex(bx, y0, 14.0, y1 - y0, "url(#cb)", "");
        let unit = if self.unit.is_empty() { String::new() } else { format!(" {}", self.unit) };
        svg.text(bx + 20.0, y0 + 10.0, &format!("{}{}", format_sig(hi), unit), &TextStyle::new(11.5, th.muted));
        svg.text(bx + 20.0, y1, &format!("{}{}", format_sig(lo), unit), &TextStyle::new(11.5, th.muted));
        svg.finish()
    }
}
