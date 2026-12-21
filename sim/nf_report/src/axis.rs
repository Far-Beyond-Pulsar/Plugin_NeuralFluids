//! Axes and the shared chart frame (title, gridlines, tick labels, axis titles).

use crate::svg::*;
use crate::theme::Theme;
use crate::ticks::*;

#[derive(Clone, Debug)]
pub struct Axis {
    pub log: bool,
    pub lo: f64,
    pub hi: f64,
    pub major: Vec<(f64, String)>,
    pub minor: Vec<f64>,
}

impl Axis {
    /// Linear axis over the data range, widened to nice values.
    pub fn linear(lo: f64, hi: f64, target: usize) -> Axis {
        let (l, h, step) = nice_domain(lo, hi, target);
        let major = nice_ticks(l, h, target).into_iter().map(|v| (v, format_tick(v, step))).collect();
        Axis { log: false, lo: l, hi: h, major, minor: vec![] }
    }
    /// Linear axis over exactly `[lo, hi]`.
    pub fn linear_exact(lo: f64, hi: f64, target: usize) -> Axis {
        let step = nice_step((hi - lo) / target.max(1) as f64);
        let major = nice_ticks(lo, hi, target).into_iter().map(|v| (v, format_tick(v, step))).collect();
        Axis { log: false, lo, hi, major, minor: vec![] }
    }
    /// Log axis with a little padding around the data.
    pub fn log(lo: f64, hi: f64) -> Axis {
        let (lo, hi) = if hi > lo { (lo, hi) } else { (lo / 2.0, hi * 2.0) };
        let span = (hi / lo).log10();
        let pad = 10f64.powf(0.04 * span.max(1.0));
        Self::log_exact(lo / pad, hi * pad)
    }
    pub fn log_exact(lo: f64, hi: f64) -> Axis {
        let t = log_ticks(lo, hi);
        Axis { log: true, lo, hi, major: t.major.into_iter().map(|v| (v, format_log(v))).collect(), minor: t.minor }
    }
    /// Axis with explicit labelled ticks (e.g. grid sizes 32, 64, 128).
    pub fn with_ticks(log: bool, lo: f64, hi: f64, ticks: &[f64]) -> Axis {
        Axis {
            log,
            lo,
            hi,
            major: ticks.iter().map(|&v| (v, format_fixed(v, if v.fract() == 0.0 { 0 } else { 1 }))).collect(),
            minor: vec![],
        }
    }
    /// Position of `v` in 0..1 along the axis.
    pub fn t(&self, v: f64) -> f64 {
        if self.log {
            (v.max(f64::MIN_POSITIVE).ln() - self.lo.ln()) / (self.hi.ln() - self.lo.ln())
        } else {
            (v - self.lo) / (self.hi - self.lo)
        }
    }
    pub fn max_label_width(&self, size: f64) -> f64 {
        self.major.iter().map(|(_, s)| text_width(s, size, false)).fold(0.0, f64::max)
    }
}

pub const PAD: f64 = 24.0;
pub const TICK_SIZE: f64 = 12.0;
pub const LABEL_SIZE: f64 = 13.0;

pub struct Frame<'a> {
    pub title: &'a str,
    pub subtitle: &'a str,
    pub x_label: &'a str,
    pub y_label: &'a str,
    pub grid_x: bool,
}

/// Header: title and subtitle; returns the y where content may start.
pub fn draw_header(svg: &mut Svg, th: &Theme, title: &str, subtitle: &str) -> f64 {
    let mut y = 34.0;
    if !title.is_empty() {
        svg.text(PAD, y, title, &TextStyle::new(21.0, th.text).bold());
        y += 22.0;
    }
    if !subtitle.is_empty() {
        svg.text(PAD, y, subtitle, &TextStyle::new(13.5, th.muted));
        y += 8.0;
    }
    y
}

/// Plot rectangle for a canvas: header above, tick labels left, `right` margin for direct labels.
pub fn plot_rect(w: f64, h: f64, header_bottom: f64, y_label_w: f64, right: f64, has_x_label: bool, x_label_lines: usize) -> Rect {
    let x0 = (PAD + y_label_w + 10.0).max(52.0);
    let top = header_bottom + 26.0;
    let bottom = h - (30.0 + 18.0 * x_label_lines as f64 + if has_x_label { 24.0 } else { 6.0 });
    Rect { x0, y0: top, x1: w - right, y1: bottom }
}

/// Gridlines, tick labels and axis titles. Draw data afterwards, clipped to the plot rect.
pub fn draw_axes(svg: &mut Svg, th: &Theme, p: &Rect, xa: &Axis, ya: &Axis, f: &Frame, x_label_lines: usize) {
    let px = |v: f64| p.x0 + xa.t(v) * (p.x1 - p.x0);
    let py = |v: f64| p.y1 - ya.t(v) * (p.y1 - p.y0);
    for &v in &ya.minor {
        let y = py(v);
        svg.line(p.x0, y, p.x1, y, th.grid_minor, 1.0, None);
    }
    for (v, s) in &ya.major {
        let y = py(*v);
        svg.line(p.x0, y, p.x1, y, th.grid, 1.0, None);
        svg.text(p.x0 - 9.0, y + 4.2, s, &TextStyle::new(TICK_SIZE, th.muted).anchor(Anchor::End));
    }
    if f.grid_x {
        for &v in &xa.minor {
            let x = px(v);
            svg.line(x, p.y0, x, p.y1, th.grid_minor, 1.0, None);
        }
    }
    for (v, s) in &xa.major {
        let x = px(*v);
        if f.grid_x {
            svg.line(x, p.y0, x, p.y1, th.grid, 1.0, None);
        }
        svg.line(x, p.y1, x, p.y1 + 5.0, th.axis, 1.0, None);
        svg.text(x, p.y1 + 20.0, s, &TextStyle::new(TICK_SIZE, th.muted).anchor(Anchor::Middle));
    }
    svg.line(p.x0, p.y1, p.x1, p.y1, th.axis, 1.5, None);
    if !f.x_label.is_empty() {
        svg.text(
            (p.x0 + p.x1) / 2.0,
            p.y1 + 22.0 + 18.0 * x_label_lines as f64 + 6.0,
            f.x_label,
            &TextStyle::new(LABEL_SIZE, th.text).anchor(Anchor::Middle),
        );
    }
    if !f.y_label.is_empty() {
        svg.text(PAD, p.y0 - 14.0, f.y_label, &TextStyle::new(LABEL_SIZE, th.text));
    }
}

