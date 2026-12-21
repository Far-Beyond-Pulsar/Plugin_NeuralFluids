//! Cost-vs-error scatter with a Pareto frontier and collision-avoiding labels.

use crate::axis::*;
use crate::svg::*;
use crate::theme::Theme;

#[derive(Clone, Debug)]
pub struct ParetoPoint {
    pub label: String,
    pub group: usize,
    pub x: f64,
    pub y: f64,
}

#[derive(Clone, Debug)]
pub struct ParetoScatter {
    pub title: String,
    pub subtitle: String,
    pub x_label: String,
    pub y_label: String,
    pub groups: Vec<String>,
    pub points: Vec<ParetoPoint>,
    pub log_x: bool,
    pub log_y: bool,
    /// Draw the non-dominated staircase (lower x and lower y are both better).
    pub frontier: bool,
    /// Connect the points of each group in x order.
    pub connect: bool,
    pub width: f64,
    pub height: f64,
}

impl Default for ParetoScatter {
    fn default() -> Self {
        ParetoScatter {
            title: String::new(),
            subtitle: String::new(),
            x_label: String::new(),
            y_label: String::new(),
            groups: vec![],
            points: vec![],
            log_x: true,
            log_y: true,
            frontier: true,
            connect: true,
            width: 960.0,
            height: 560.0,
        }
    }
}

/// Indices of points no other point beats in both coordinates.
pub fn frontier_indices(pts: &[(f64, f64)]) -> Vec<usize> {
    let mut idx: Vec<usize> = (0..pts.len())
        .filter(|&i| !pts.iter().enumerate().any(|(j, q)| j != i && q.0 <= pts[i].0 && q.1 <= pts[i].1 && (q.0 < pts[i].0 || q.1 < pts[i].1)))
        .collect();
    idx.sort_by(|&a, &b| pts[a].0.partial_cmp(&pts[b].0).unwrap());
    idx
}

impl ParetoScatter {
    pub fn to_svg(&self, th: &Theme) -> String {
        let mut svg = Svg::new(self.width, self.height, th.bg);
        let hb = draw_header(&mut svg, th, &self.title, &self.subtitle);
        let ok = |q: &&ParetoPoint| q.x.is_finite() && q.y.is_finite() && (!self.log_x || q.x > 0.0) && (!self.log_y || q.y > 0.0);
        let pts: Vec<&ParetoPoint> = self.points.iter().filter(ok).collect();
        let (xlo, xhi) = pts.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), q| (a.min(q.x), b.max(q.x)));
        let (ylo, yhi) = pts.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), q| (a.min(q.y), b.max(q.y)));
        let (xlo, xhi, ylo, yhi) = if pts.is_empty() { (1.0, 10.0, 1.0, 10.0) } else { (xlo, xhi, ylo, yhi) };
        // extra headroom so labels beside the extreme points stay inside
        let xa = if self.log_x {
            let s = (xhi / xlo).log10().max(0.5);
            Axis::log(xlo / 10f64.powf(0.06 * s), xhi * 10f64.powf(0.18 * s))
        } else {
            Axis::linear(xlo.min(0.0), xhi + (xhi - xlo) * 0.15, 8)
        };
        let ya = if self.log_y {
            let s = (yhi / ylo).log10().max(0.5);
            Axis::log(ylo / 10f64.powf(0.1 * s), yhi * 10f64.powf(0.1 * s))
        } else {
            Axis::linear(ylo.min(0.0), yhi + (yhi - ylo) * 0.1, 6)
        };
        let p = plot_rect(self.width, self.height, hb, ya.max_label_width(TICK_SIZE), PAD + 8.0, !self.x_label.is_empty(), 1);
        let px = |v: f64| p.x0 + xa.t(v) * (p.x1 - p.x0);
        let py = |v: f64| p.y1 - ya.t(v) * (p.y1 - p.y0);
        let f = Frame { title: "", subtitle: "", x_label: &self.x_label, y_label: &self.y_label, grid_x: true };
        draw_axes(&mut svg, th, &p, &xa, &ya, &f, 1);

        svg.begin_clip(p.x0 - 8.0, p.y0 - 8.0, p.x1 - p.x0 + 16.0, p.y1 - p.y0 + 16.0);
        if self.frontier {
            let xy: Vec<(f64, f64)> = pts.iter().map(|q| (q.x, q.y)).collect();
            let fi = frontier_indices(&xy);
            let mut stair: Vec<(f64, f64)> = vec![];
            for (k, &i) in fi.iter().enumerate() {
                let (x, y) = (px(pts[i].x), py(pts[i].y));
                if k > 0 {
                    stair.push((x, stair.last().unwrap().1));
                }
                stair.push((x, y));
            }
            if let Some(&(lx, ly)) = stair.last() {
                let _ = (lx, ly);
            }
            svg.polyline(&stair, th.reference, 1.5, Some("5 4"), 0.9);
        }
        if self.connect {
            for g in 0..self.groups.len() {
                let mut gp: Vec<&&ParetoPoint> = pts.iter().filter(|q| q.group == g).collect();
                gp.sort_by(|a, b| a.x.partial_cmp(&b.x).unwrap());
                let line: Vec<(f64, f64)> = gp.iter().map(|q| (px(q.x), py(q.y))).collect();
                svg.polyline(&line, th.color(g), 1.8, None, 0.75);
            }
        }
        for q in &pts {
            svg.marker(q.group, px(q.x), py(q.y), 5.0, th.color(q.group), th.bg);
        }

        // labels: group name (bold) at its first point, then per-point labels; each tries 8 spots.
        let mut obstacles: Vec<Rect> = pts.iter().map(|q| Rect { x0: px(q.x) - 7.0, x1: px(q.x) + 7.0, y0: py(q.y) - 7.0, y1: py(q.y) + 7.0 }).collect();
        let mut todo: Vec<(usize, String, bool)> = vec![];
        for (g, name) in self.groups.iter().enumerate() {
            if let Some((i, _)) = pts.iter().enumerate().filter(|(_, q)| q.group == g).min_by(|a, b| a.1.x.partial_cmp(&b.1.x).unwrap()) {
                todo.push((i, name.clone(), true));
            }
        }
        for (i, q) in pts.iter().enumerate() {
            if !q.label.is_empty() {
                todo.push((i, q.label.clone(), false));
            }
        }
        let bounds = Rect { x0: p.x0 + 2.0, y0: p.y0 + 2.0, x1: p.x1 - 2.0, y1: p.y1 - 2.0 };
        for (i, text, bold) in todo {
            let size = if bold { 13.0 } else { 11.5 };
            let w = text_width(&text, size, bold);
            let h = size + 2.0;
            let (cx, cy) = (px(pts[i].x), py(pts[i].y));
            let g = 9.0;
            // (anchor point of box corner offset) candidates: E, NE, SE, N, S, NW, SW, W
            let cands = [
                (g, -h / 2.0),
                (g * 0.8, -h - g * 0.5),
                (g * 0.8, g * 0.5),
                (-w / 2.0, -h - g),
                (-w / 2.0, g),
                (-w - g * 0.8, -h - g * 0.5),
                (-w - g * 0.8, g * 0.5),
                (-w - g, -h / 2.0),
            ];
            let mut best: Option<(f64, Rect)> = None;
            for (k, (dx, dy)) in cands.iter().enumerate() {
                let r = Rect { x0: cx + dx, x1: cx + dx + w, y0: cy + dy, y1: cy + dy + h };
                let mut cost = k as f64 * 0.1;
                if !bounds.contains(&r) {
                    cost += 50.0;
                }
                cost += 100.0 * obstacles.iter().filter(|o| o.overlaps(&r)).count() as f64;
                if best.map_or(true, |b| cost < b.0) {
                    best = Some((cost, r));
                }
            }
            let r = best.unwrap().1;
            let col = if bold { th.text } else { th.muted };
            svg.text(r.x0, r.y1 - 3.5, &text, &{
                let mut s = TextStyle::new(size, col).halo(th.bg);
                s.bold = bold;
                s
            });
            obstacles.push(r.inflate(1.0));
        }
        svg.end_group();
        svg.text(p.x1 - 8.0, p.y0 + 18.0, "lower left is better", &TextStyle::new(12.0, th.muted).italic().anchor(Anchor::End).halo(th.bg));
        svg.finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn frontier() {
        let f = frontier_indices(&[(1.0, 5.0), (2.0, 3.0), (3.0, 4.0), (4.0, 1.0), (5.0, 2.0)]);
        assert_eq!(f, vec![0, 1, 3]);
    }
}
