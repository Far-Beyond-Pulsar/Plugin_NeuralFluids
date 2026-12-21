//! Grouped and stacked bar charts.

use crate::axis::*;
use crate::svg::*;
use crate::theme::Theme;
use crate::ticks::format_sig;

#[derive(Clone, Debug, Default)]
pub struct BarSeries {
    pub name: String,
    /// One value per category (NaN = missing).
    pub values: Vec<f64>,
}

#[derive(Clone, Debug)]
pub struct BarChart {
    pub title: String,
    pub subtitle: String,
    pub x_label: String,
    pub y_label: String,
    pub categories: Vec<String>,
    pub series: Vec<BarSeries>,
    /// Stack the series (per-stage time breakdowns) instead of grouping them.
    pub stacked: bool,
    pub log_y: bool,
    pub value_labels: bool,
    pub width: f64,
    pub height: f64,
}

impl Default for BarChart {
    fn default() -> Self {
        BarChart {
            title: String::new(),
            subtitle: String::new(),
            x_label: String::new(),
            y_label: String::new(),
            categories: vec![],
            series: vec![],
            stacked: false,
            log_y: false,
            value_labels: true,
            width: 960.0,
            height: 540.0,
        }
    }
}

impl BarChart {
    pub fn to_svg(&self, th: &Theme) -> String {
        let mut svg = Svg::new(self.width, self.height, th.bg);
        let mut hb = draw_header(&mut svg, th, &self.title, &self.subtitle);
        let nc = self.categories.len().max(1);
        let ns = self.series.len().max(1);
        let val = |s: usize, c: usize| self.series[s].values.get(c).cloned().filter(|v| v.is_finite()).unwrap_or(0.0);

        // value range
        let (mut lo, mut hi) = (f64::INFINITY, 0.0f64);
        for c in 0..self.categories.len() {
            if self.stacked {
                hi = hi.max((0..self.series.len()).map(|s| val(s, c)).sum::<f64>());
            } else {
                for s in 0..self.series.len() {
                    let v = val(s, c);
                    hi = hi.max(v);
                    if v > 0.0 {
                        lo = lo.min(v);
                    }
                }
            }
        }
        if hi <= 0.0 {
            hi = 1.0;
        }
        let log = self.log_y && !self.stacked && lo.is_finite();
        // room above the tallest bar for its value label
        let ya = if log { Axis::log(lo / 3.0, hi * 1.6) } else { Axis::linear(0.0, hi * 1.08, 6) };

        // legend row for grouped series
        if !self.stacked && self.series.len() > 1 {
            hb += 6.0;
            let mut x = PAD;
            for (i, s) in self.series.iter().enumerate() {
                svg.rect(x, hb - 9.0, 12.0, 12.0, th.color(i));
                svg.text(x + 18.0, hb + 2.0, &s.name, &TextStyle::new(12.5, th.text));
                x += 18.0 + text_width(&s.name, 12.5, false) + 22.0;
            }
            hb += 8.0;
        }

        let right = if self.stacked {
            self.series.iter().map(|s| text_width(&s.name, 12.5, true)).fold(0.0, f64::max) + 40.0 + PAD
        } else {
            PAD
        };
        // category label wrapping
        let probe = plot_rect(self.width, self.height, hb, ya.max_label_width(TICK_SIZE), right, !self.x_label.is_empty(), 1);
        let slot = (probe.x1 - probe.x0) / nc as f64;
        let wrapped: Vec<Vec<String>> = self.categories.iter().map(|c| wrap_text(c, slot * 0.92, 12.5, false)).collect();
        let lines = wrapped.iter().map(|w| w.len()).max().unwrap_or(1);
        let p = plot_rect(self.width, self.height, hb, ya.max_label_width(TICK_SIZE), right, !self.x_label.is_empty(), lines);
        let slot = (p.x1 - p.x0) / nc as f64;
        let py = |v: f64| p.y1 - ya.t(v) * (p.y1 - p.y0);

        let xa = Axis { log: false, lo: 0.0, hi: 1.0, major: vec![], minor: vec![] };
        let f = Frame { title: "", subtitle: "", x_label: &self.x_label, y_label: &self.y_label, grid_x: false };
        draw_axes(&mut svg, th, &p, &xa, &ya, &f, lines);
        for (c, w) in wrapped.iter().enumerate() {
            let cx = p.x0 + slot * (c as f64 + 0.5);
            for (k, line) in w.iter().enumerate() {
                svg.text(cx, p.y1 + 20.0 + 16.0 * k as f64, line, &TextStyle::new(12.5, th.text).anchor(Anchor::Middle));
            }
        }

        let group_w = slot * 0.74;
        let base = if log { ya.lo } else { 0.0 };
        if self.stacked {
            let bw = group_w.min(120.0);
            for c in 0..self.categories.len() {
                let cx = p.x0 + slot * (c as f64 + 0.5);
                let mut acc = 0.0;
                for s in 0..self.series.len() {
                    let v = val(s, c);
                    if v <= 0.0 {
                        continue;
                    }
                    let (y_top, y_bot) = (py(acc + v), py(acc));
                    let col = th.color(s);
                    svg.rect_ex(cx - bw / 2.0, y_top, bw, y_bot - y_top, col, &format!("stroke=\"{}\" stroke-width=\"1.2\"", th.bg));
                    let label = format_sig(v);
                    if self.value_labels && y_bot - y_top >= 16.0 && text_width(&label, 11.5, false) < bw - 6.0 {
                        svg.text(cx, (y_top + y_bot) / 2.0 + 4.0, &label, &TextStyle::new(11.5, th.text_on(col)).anchor(Anchor::Middle));
                    }
                    acc += v;
                }
                svg.text(cx, py(acc) - 7.0, &format_sig(acc), &TextStyle::new(12.5, th.text).bold().anchor(Anchor::Middle));
            }
            // direct labels beside the last bar, ordered by stack position
            if nc > 0 {
                let c = nc - 1;
                let cx = p.x0 + slot * (c as f64 + 0.5);
                let mut acc = 0.0;
                let mut items: Vec<(f64, usize)> = vec![];
                for s in 0..self.series.len() {
                    let v = val(s, c);
                    if v > 0.0 {
                        items.push((py(acc + v / 2.0), s));
                    }
                    acc += v;
                }
                let ys: Vec<f64> = items.iter().map(|i| i.0).collect();
                let placed = spread(&ys, 16.0, p.y0 + 4.0, p.y1);
                let x = cx + bw.min(group_w) / 2.0 + 8.0;
                for (k, (y0, s)) in items.iter().enumerate() {
                    let col = th.color(*s);
                    svg.polyline(&[(cx + bw / 2.0, *y0), (x + 2.0, placed[k])], col, 1.2, None, 0.9);
                    svg.rect(x + 4.0, placed[k] - 5.0, 10.0, 10.0, col);
                    svg.text(x + 20.0, placed[k] + 4.3, &self.series[*s].name, &TextStyle::new(12.5, th.text).bold());
                }
            }
        } else {
            let bw = (group_w / ns as f64).min(64.0);
            let used = bw * ns as f64;
            for c in 0..self.categories.len() {
                let gx = p.x0 + slot * (c as f64 + 0.5) - used / 2.0;
                for s in 0..self.series.len() {
                    let v = val(s, c);
                    if v <= 0.0 && log {
                        continue;
                    }
                    let (y_top, y_bot) = (py(v.max(base)), py(base));
                    let x = gx + bw * s as f64;
                    svg.rect_ex(x + 1.0, y_top, bw - 2.0, (y_bot - y_top).max(0.0), th.color(s), "rx=\"2\"");
                    let label = format_sig(v);
                    if self.value_labels && text_width(&label, 11.5, false) <= bw + 14.0 {
                        svg.text(x + bw / 2.0, y_top - 6.0, &label, &TextStyle::new(11.5, th.text).anchor(Anchor::Middle));
                    }
                }
            }
        }
        svg.finish()
    }
}
