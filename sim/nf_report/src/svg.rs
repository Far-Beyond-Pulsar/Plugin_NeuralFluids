//! A tiny deterministic SVG string builder and a text-width estimator.

pub const FONT_STACK: &str = "Segoe UI, Arial, Helvetica, sans-serif";

/// Format a float with at most two decimals, no trailing zeros, no `-0`.
pub fn n(v: f64) -> String {
    let s = format!("{:.2}", v);
    let s = s.trim_end_matches('0').trim_end_matches('.').to_string();
    if s == "-0" || s.is_empty() { "0".into() } else { s }
}

pub fn esc(s: &str) -> String {
    s.replace('&', "&amp;").replace('<', "&lt;").replace('>', "&gt;").replace('"', "&quot;")
}

/// Estimated advance width of `s` in a Segoe UI / Arial-like face, in px.
pub fn text_width(s: &str, size: f64, bold: bool) -> f64 {
    let mut w = 0.0;
    for ch in s.chars() {
        w += match ch {
            'i' | 'l' | 'j' | 'I' | '.' | ',' | ':' | ';' | '\'' | '|' | '!' => 0.27,
            ' ' => 0.28,
            'f' | 't' | 'r' | '(' | ')' | '[' | ']' | '{' | '}' | '-' | '\u{2013}' | '/' => 0.34,
            'm' => 0.84,
            'w' | 'M' | 'W' | '@' | '%' => 0.90,
            '0'..='9' => 0.56,
            'A'..='Z' => 0.64,
            '\u{00d7}' | '\u{2248}' | '\u{2192}' | '\u{2190}' | '\u{2199}' | '\u{00b7}' | '+' | '=' | '<' | '>' => 0.6,
            _ => 0.53,
        };
    }
    w * size * if bold { 1.07 } else { 1.0 } * 1.03
}

/// Break `s` at spaces into lines no wider than `max_w`.
pub fn wrap_text(s: &str, max_w: f64, size: f64, bold: bool) -> Vec<String> {
    let mut lines: Vec<String> = vec![];
    let mut cur = String::new();
    for word in s.split_whitespace() {
        let cand = if cur.is_empty() { word.to_string() } else { format!("{cur} {word}") };
        if cur.is_empty() || text_width(&cand, size, bold) <= max_w {
            cur = cand;
        } else {
            lines.push(std::mem::take(&mut cur));
            cur = word.to_string();
        }
    }
    if !cur.is_empty() {
        lines.push(cur);
    }
    if lines.is_empty() {
        lines.push(String::new());
    }
    lines
}

#[derive(Clone, Copy, PartialEq)]
pub enum Anchor {
    Start,
    Middle,
    End,
}

#[derive(Clone)]
pub struct TextStyle<'a> {
    pub size: f64,
    pub bold: bool,
    pub italic: bool,
    pub anchor: Anchor,
    pub fill: &'a str,
    /// Background-coloured outline so text stays readable across lines.
    pub halo: Option<&'a str>,
}

impl<'a> TextStyle<'a> {
    pub fn new(size: f64, fill: &'a str) -> Self {
        TextStyle { size, bold: false, italic: false, anchor: Anchor::Start, fill, halo: None }
    }
    pub fn bold(mut self) -> Self {
        self.bold = true;
        self
    }
    pub fn italic(mut self) -> Self {
        self.italic = true;
        self
    }
    pub fn anchor(mut self, a: Anchor) -> Self {
        self.anchor = a;
        self
    }
    pub fn halo(mut self, c: &'a str) -> Self {
        self.halo = Some(c);
        self
    }
}

pub struct Svg {
    pub w: f64,
    pub h: f64,
    defs: String,
    body: String,
    clip_id: u32,
}

impl Svg {
    pub fn new(w: f64, h: f64, bg: &str) -> Self {
        let mut s = Svg { w, h, defs: String::new(), body: String::new(), clip_id: 0 };
        s.rect(0.0, 0.0, w, h, bg);
        s
    }
    pub fn rect(&mut self, x: f64, y: f64, w: f64, h: f64, fill: &str) {
        self.body.push_str(&format!("<rect x=\"{}\" y=\"{}\" width=\"{}\" height=\"{}\" fill=\"{}\"/>\n", n(x), n(y), n(w), n(h), fill));
    }
    pub fn rect_ex(&mut self, x: f64, y: f64, w: f64, h: f64, fill: &str, extra: &str) {
        self.body.push_str(&format!("<rect x=\"{}\" y=\"{}\" width=\"{}\" height=\"{}\" fill=\"{}\" {}/>\n", n(x), n(y), n(w), n(h), fill, extra));
    }
    pub fn line(&mut self, x1: f64, y1: f64, x2: f64, y2: f64, stroke: &str, width: f64, dash: Option<&str>) {
        let d = dash.map(|d| format!(" stroke-dasharray=\"{d}\"")).unwrap_or_default();
        self.body.push_str(&format!(
            "<line x1=\"{}\" y1=\"{}\" x2=\"{}\" y2=\"{}\" stroke=\"{}\" stroke-width=\"{}\"{}/>\n",
            n(x1), n(y1), n(x2), n(y2), stroke, n(width), d
        ));
    }
    pub fn polyline(&mut self, pts: &[(f64, f64)], stroke: &str, width: f64, dash: Option<&str>, opacity: f64) {
        if pts.len() < 2 {
            return;
        }
        let p: Vec<String> = pts.iter().map(|(x, y)| format!("{},{}", n(*x), n(*y))).collect();
        let d = dash.map(|d| format!(" stroke-dasharray=\"{d}\"")).unwrap_or_default();
        self.body.push_str(&format!(
            "<polyline points=\"{}\" fill=\"none\" stroke=\"{}\" stroke-width=\"{}\" stroke-linejoin=\"round\" stroke-linecap=\"round\" stroke-opacity=\"{}\"{}/>\n",
            p.join(" "), stroke, n(width), n(opacity), d
        ));
    }
    pub fn polygon(&mut self, pts: &[(f64, f64)], fill: &str, opacity: f64) {
        let p: Vec<String> = pts.iter().map(|(x, y)| format!("{},{}", n(*x), n(*y))).collect();
        self.body.push_str(&format!("<polygon points=\"{}\" fill=\"{}\" fill-opacity=\"{}\"/>\n", p.join(" "), fill, n(opacity)));
    }
    pub fn circle(&mut self, cx: f64, cy: f64, r: f64, fill: &str, stroke: &str, sw: f64) {
        self.body.push_str(&format!(
            "<circle cx=\"{}\" cy=\"{}\" r=\"{}\" fill=\"{}\" stroke=\"{}\" stroke-width=\"{}\"/>\n",
            n(cx), n(cy), n(r), fill, stroke, n(sw)
        ));
    }
    /// Marker shapes 0..3: circle, square, diamond, triangle. `bg` outlines it so it separates from lines.
    pub fn marker(&mut self, shape: usize, cx: f64, cy: f64, r: f64, fill: &str, bg: &str) {
        match shape % 4 {
            0 => self.circle(cx, cy, r, fill, bg, 1.5),
            1 => {
                let h = r * 0.9;
                self.body.push_str(&format!(
                    "<rect x=\"{}\" y=\"{}\" width=\"{}\" height=\"{}\" fill=\"{}\" stroke=\"{}\" stroke-width=\"1.5\"/>\n",
                    n(cx - h), n(cy - h), n(2.0 * h), n(2.0 * h), fill, bg
                ));
            }
            2 => {
                let h = r * 1.3;
                self.poly_shape(&[(cx, cy - h), (cx + h, cy), (cx, cy + h), (cx - h, cy)], fill, bg);
            }
            _ => {
                let h = r * 1.25;
                self.poly_shape(&[(cx, cy - h), (cx + h, cy + h * 0.8), (cx - h, cy + h * 0.8)], fill, bg);
            }
        }
    }
    fn poly_shape(&mut self, pts: &[(f64, f64)], fill: &str, stroke: &str) {
        let p: Vec<String> = pts.iter().map(|(x, y)| format!("{},{}", n(*x), n(*y))).collect();
        self.body.push_str(&format!(
            "<polygon points=\"{}\" fill=\"{}\" stroke=\"{}\" stroke-width=\"1.5\" stroke-linejoin=\"round\"/>\n",
            p.join(" "), fill, stroke
        ));
    }
    pub fn text(&mut self, x: f64, y: f64, s: &str, st: &TextStyle) {
        let anchor = match st.anchor {
            Anchor::Start => "start",
            Anchor::Middle => "middle",
            Anchor::End => "end",
        };
        let halo = st
            .halo
            .map(|c| format!(" stroke=\"{}\" stroke-width=\"3.5\" stroke-linejoin=\"round\" paint-order=\"stroke\"", c))
            .unwrap_or_default();
        self.body.push_str(&format!(
            "<text x=\"{}\" y=\"{}\" font-size=\"{}\" text-anchor=\"{}\" fill=\"{}\"{}{}{}>{}</text>\n",
            n(x), n(y), n(st.size), anchor, st.fill,
            if st.bold { " font-weight=\"bold\"" } else { "" },
            if st.italic { " font-style=\"italic\"" } else { "" },
            halo, esc(s)
        ));
    }
    /// Open a clip group over a rectangle; close with [`Svg::end_group`].
    pub fn begin_clip(&mut self, x: f64, y: f64, w: f64, h: f64) {
        self.clip_id += 1;
        self.defs.push_str(&format!(
            "<clipPath id=\"c{}\"><rect x=\"{}\" y=\"{}\" width=\"{}\" height=\"{}\"/></clipPath>\n",
            self.clip_id, n(x), n(y), n(w), n(h)
        ));
        self.body.push_str(&format!("<g clip-path=\"url(#c{})\">\n", self.clip_id));
    }
    pub fn end_group(&mut self) {
        self.body.push_str("</g>\n");
    }
    pub fn def(&mut self, s: &str) {
        self.defs.push_str(s);
    }
    pub fn raw(&mut self, s: &str) {
        self.body.push_str(s);
    }
    pub fn finish(self) -> String {
        format!(
            "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"{w}\" height=\"{h}\" viewBox=\"0 0 {w} {h}\" font-family=\"{f}\">\n<defs>\n{d}</defs>\n{b}</svg>\n",
            w = n(self.w), h = n(self.h), f = FONT_STACK, d = self.defs, b = self.body
        )
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Rect {
    pub x0: f64,
    pub y0: f64,
    pub x1: f64,
    pub y1: f64,
}

impl Rect {
    pub fn overlaps(&self, o: &Rect) -> bool {
        self.x0 < o.x1 && o.x0 < self.x1 && self.y0 < o.y1 && o.y0 < self.y1
    }
    pub fn contains(&self, o: &Rect) -> bool {
        o.x0 >= self.x0 && o.x1 <= self.x1 && o.y0 >= self.y0 && o.y1 <= self.y1
    }
    pub fn inflate(&self, d: f64) -> Rect {
        Rect { x0: self.x0 - d, y0: self.y0 - d, x1: self.x1 + d, y1: self.y1 + d }
    }
}

/// Move label centres apart so neighbours are at least `gap` apart, keeping order and staying in
/// `[lo, hi]`. Returns the new positions in the input order.
pub fn spread(ys: &[f64], gap: f64, lo: f64, hi: f64) -> Vec<f64> {
    let mut idx: Vec<usize> = (0..ys.len()).collect();
    idx.sort_by(|&a, &b| ys[a].partial_cmp(&ys[b]).unwrap().then(a.cmp(&b)));
    let mut pos: Vec<f64> = idx.iter().map(|&i| ys[i].clamp(lo, hi)).collect();
    for _ in 0..50 {
        let mut moved = false;
        for i in 1..pos.len() {
            let d = pos[i] - pos[i - 1];
            if d < gap - 1e-9 {
                let push = (gap - d) / 2.0;
                pos[i - 1] -= push;
                pos[i] += push;
                moved = true;
            }
        }
        if let Some(f) = pos.first_mut() {
            if *f < lo {
                *f = lo;
            }
        }
        if let Some(l) = pos.last_mut() {
            if *l > hi {
                *l = hi;
            }
        }
        if !moved {
            break;
        }
    }
    // final hard pass from the top to guarantee the gap
    for i in 1..pos.len() {
        if pos[i] - pos[i - 1] < gap {
            pos[i] = pos[i - 1] + gap;
        }
    }
    let mut out = vec![0.0; ys.len()];
    for (k, &i) in idx.iter().enumerate() {
        out[i] = pos[k];
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn numbers() {
        assert_eq!(n(1.0), "1");
        assert_eq!(n(1.2345), "1.23");
        assert_eq!(n(-0.001), "0");
    }
    #[test]
    fn spread_keeps_gap_and_order() {
        let p = spread(&[10.0, 11.0, 12.0, 100.0], 14.0, 0.0, 200.0);
        for w in p.windows(2) {
            assert!(w[1] - w[0] >= 14.0 - 1e-6, "{p:?}");
        }
        let p = spread(&[50.0, 10.0], 14.0, 0.0, 200.0);
        assert!(p[0] > p[1]);
    }
    #[test]
    fn widths_are_sane() {
        let w = text_width("1,000 fps", 12.0, false);
        assert!(w > 40.0 && w < 70.0, "{w}");
        assert!(wrap_text("multigrid V(2,2) cycle", 80.0, 12.0, false).len() >= 2);
    }
}
