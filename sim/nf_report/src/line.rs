//! Multi-series line chart.

use crate::axis::*;
use crate::svg::*;
use crate::theme::Theme;

#[derive(Clone, Debug, Default)]
pub struct Series {
    pub name: String,
    pub points: Vec<(f64, f64)>,
    /// Optional (lo, hi) band per point, same order as `points`.
    pub band: Option<Vec<(f64, f64)>>,
    pub markers: bool,
    pub dashed: bool,
    /// Palette index; defaults to the series position.
    pub color: Option<usize>,
}

#[derive(Clone, Debug)]
pub struct RefLine {
    pub value: f64,
    pub label: String,
}

#[derive(Clone, Debug)]
pub struct LineChart {
    pub title: String,
    pub subtitle: String,
    pub x_label: String,
    pub y_label: String,
    pub log_x: bool,
    pub log_y: bool,
    pub series: Vec<Series>,
    /// Horizontal reference lines, drawn dashed with a label.
    pub ref_lines: Vec<RefLine>,
    pub x_ticks: Option<Vec<f64>>,
    pub x_range: Option<(f64, f64)>,
    pub y_range: Option<(f64, f64)>,
    /// Linear y axes start at zero unless this is false.
    pub y_zero: bool,
    pub width: f64,
    pub height: f64,
}

impl Default for LineChart {
    fn default() -> Self {
        LineChart {
            title: String::new(),
            subtitle: String::new(),
            x_label: String::new(),
            y_label: String::new(),
            log_x: false,
            log_y: false,
            series: vec![],
            ref_lines: vec![],
            x_ticks: None,
            x_range: None,
            y_range: None,
            y_zero: true,
            width: 960.0,
            height: 540.0,
        }
    }
}

fn extent(it: impl Iterator<Item = f64>) -> (f64, f64) {
    it.fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), v| (a.min(v), b.max(v)))
}

impl LineChart {
    fn usable(&self, p: &(f64, f64)) -> bool {
        p.0.is_finite() && p.1.is_finite() && (!self.log_x || p.0 > 0.0) && (!self.log_y || p.1 > 0.0)
    }

    pub fn to_svg(&self, th: &Theme) -> String {
        let mut svg = Svg::new(self.width, self.height, th.bg);
        let hb = draw_header(&mut svg, th, &self.title, &self.subtitle);

        let pts: Vec<Vec<(f64, f64)>> = self.series.iter().map(|s| s.points.iter().cloned().filter(|p| self.usable(p)).collect()).collect();
        let (mut xlo, mut xhi) = extent(pts.iter().flatten().map(|p| p.0));
        let (mut ylo, mut yhi) = extent(pts.iter().flatten().map(|p| p.1));
        for s in &self.series {
            if let Some(b) = &s.band {
                for (lo, hi) in b {
                    if lo.is_finite() && (!self.log_y || *lo > 0.0) {
                        ylo = ylo.min(*lo);
                    }
                    if hi.is_finite() {
                        yhi = yhi.max(*hi);
                    }
                }
            }
        }
        if !xlo.is_finite() {
            xlo = 0.0;
            xhi = 1.0;
            ylo = 0.0;
            yhi = 1.0;
        }
        for r in &self.ref_lines {
            if r.value.is_finite() && (!self.log_y || r.value > 0.0) {
                ylo = ylo.min(r.value);
                yhi = yhi.max(r.value);
            }
        }
        if let Some(t) = &self.x_ticks {
            for v in t {
                xlo = xlo.min(*v);
                xhi = xhi.max(*v);
            }
        }
        let xa = if let Some((a, b)) = self.x_range {
            if self.log_x { Axis::log_exact(a, b) } else { Axis::linear_exact(a, b, 8) }
        } else if let Some(t) = &self.x_ticks {
            let (a, b) = if self.log_x {
                let pad = 10f64.powf(0.03 * (xhi / xlo).log10().max(1.0));
                (xlo / pad, xhi * pad)
            } else {
                let pad = (xhi - xlo) * 0.03;
                (xlo - pad, xhi + pad)
            };
            Axis::with_ticks(self.log_x, a, b, t)
        } else if self.log_x {
            Axis::log(xlo, xhi)
        } else {
            Axis::linear(xlo, xhi, 8)
        };
        let ya = if let Some((a, b)) = self.y_range {
            if self.log_y { Axis::log_exact(a, b) } else { Axis::linear_exact(a, b, 6) }
        } else if self.log_y {
            Axis::log(ylo, yhi)
        } else {
            Axis::linear(if self.y_zero && ylo > -0.05 * yhi.abs() { 0.0 } else { ylo }, yhi, 6)
        };

        let label_size = 12.5;
        let lw = self.series.iter().map(|s| text_width(&s.name, label_size, true)).fold(0.0, f64::max);
        let right = if self.series.is_empty() { PAD } else { (lw + 36.0 + PAD).max(PAD + 20.0) };
        let p = plot_rect(self.width, self.height, hb, ya.max_label_width(TICK_SIZE), right, !self.x_label.is_empty(), 1);
        let px = |v: f64| p.x0 + xa.t(v) * (p.x1 - p.x0);
        let py = |v: f64| p.y1 - ya.t(v) * (p.y1 - p.y0);

        let f = Frame { title: &self.title, subtitle: &self.subtitle, x_label: &self.x_label, y_label: &self.y_label, grid_x: true };
        draw_axes(&mut svg, th, &p, &xa, &ya, &f, 1);

        // everything in the plot is clipped (with room for markers at the border)
        svg.begin_clip(p.x0 - 8.0, p.y0 - 8.0, p.x1 - p.x0 + 16.0, p.y1 - p.y0 + 8.0 + 8.0);

        for (i, s) in self.series.iter().enumerate() {
            if let Some(b) = &s.band {
                let col = th.color(s.color.unwrap_or(i));
                let ok: Vec<(f64, (f64, f64))> = s.points.iter().cloned().zip(b.iter().cloned()).filter(|(pt, _)| self.usable(pt)).map(|(pt, b)| (pt.0, b)).collect();
                if ok.len() >= 2 {
                    let mut poly: Vec<(f64, f64)> = ok.iter().map(|(x, b)| (px(*x), py(b.1))).collect();
                    poly.extend(ok.iter().rev().map(|(x, b)| (px(*x), py(b.0.max(if self.log_y { 1e-300 } else { f64::MIN })))));
                    svg.polygon(&poly, col, 0.16);
                }
            }
        }

        // series sample points for label collision tests
        let mut samples: Vec<(f64, f64)> = vec![];
        for (i, s) in self.series.iter().enumerate() {
            let col = th.color(s.color.unwrap_or(i));
            let line: Vec<(f64, f64)> = pts[i].iter().map(|&(x, y)| (px(x), py(y))).collect();
            for w in line.windows(2) {
                let len = ((w[1].0 - w[0].0).powi(2) + (w[1].1 - w[0].1).powi(2)).sqrt();
                let k = (len / 4.0).ceil().max(1.0) as usize;
                for j in 0..=k {
                    let t = j as f64 / k as f64;
                    samples.push((w[0].0 + (w[1].0 - w[0].0) * t, w[0].1 + (w[1].1 - w[0].1) * t));
                }
            }
            svg.polyline(&line, col, 2.4, if s.dashed { Some("7 5") } else { None }, 1.0);
            if s.markers {
                for &(x, y) in &line {
                    svg.marker(i, x, y, 4.0, col, th.bg);
                }
            }
        }

        // reference lines, labels placed where no series passes
        let mut ref_boxes: Vec<Rect> = vec![];
        for r in &self.ref_lines {
            if !(r.value.is_finite() && (!self.log_y || r.value > 0.0)) {
                continue;
            }
            let y = py(r.value);
            if y < p.y0 - 1.0 || y > p.y1 + 1.0 {
                continue;
            }
            svg.line(p.x0, y, p.x1, y, th.reference, 1.4, Some("6 4"));
            let w = text_width(&r.label, 12.0, false);
            let cands = [
                p.x0 + 8.0,
                p.x1 - 8.0 - w,
                (p.x0 + p.x1) / 2.0 - w / 2.0,
                p.x0 + (p.x1 - p.x0) * 0.25,
                p.x0 + (p.x1 - p.x0) * 0.75 - w / 2.0,
            ];
            let mut best = (usize::MAX, cands[0], y - 6.0);
            for &cx in &cands {
                for &ty in &[y - 6.0, y + 15.0] {
                    let b = Rect { x0: cx - 2.0, x1: cx + w + 2.0, y0: ty - 13.0, y1: ty + 3.0 };
                    if b.x0 < p.x0 || b.x1 > p.x1 || b.y0 < p.y0 || b.y1 > p.y1 {
                        continue;
                    }
                    let hits = samples.iter().filter(|s| s.0 >= b.x0 && s.0 <= b.x1 && s.1 >= b.y0 && s.1 <= b.y1).count()
                        + ref_boxes.iter().filter(|o| o.overlaps(&b)).count() * 1000;
                    if hits < best.0 {
                        best = (hits, cx, ty);
                    }
                    if hits == 0 {
                        break;
                    }
                }
                if best.0 == 0 {
                    break;
                }
            }
            ref_boxes.push(Rect { x0: best.1 - 2.0, x1: best.1 + w + 2.0, y0: best.2 - 13.0, y1: best.2 + 3.0 });
            svg.text(best.1, best.2, &r.label, &TextStyle::new(12.0, th.reference).italic().halo(th.bg));
        }
        svg.end_group();

        // direct labels in the right margin
        if !self.series.is_empty() {
            let ends: Vec<Option<(f64, f64)>> = pts.iter().map(|v| v.last().map(|&(x, y)| (px(x), py(y)))).collect();
            let idx: Vec<usize> = (0..self.series.len()).filter(|&i| ends[i].is_some()).collect();
            let ys: Vec<f64> = idx.iter().map(|&i| ends[i].unwrap().1).collect();
            let placed = spread(&ys, 17.0, p.y0 + 6.0, p.y1 - 4.0);
            for (k, &i) in idx.iter().enumerate() {
                let col = th.color(self.series[i].color.unwrap_or(i));
                let (ex, ey) = ends[i].unwrap();
                let ly = placed[k];
                if ex < p.x1 - 6.0 || (ly - ey).abs() > 3.0 {
                    svg.polyline(&[(ex + 5.0, ey), (p.x1 + 4.0, ly)], col, 1.2, Some("2 3"), 0.8);
                }
                svg.line(p.x1 + 6.0, ly, p.x1 + 20.0, ly, col, 2.6, None);
                svg.text(p.x1 + 25.0, ly + 4.3, &self.series[i].name, &TextStyle::new(label_size, th.text).bold());
            }
        }
        svg.finish()
    }
}
