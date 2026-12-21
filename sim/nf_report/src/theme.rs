//! Colours. One light and one dark theme; every palette entry is checked against its background
//! by a test (WCAG contrast of at least 3:1 for graphical marks, 4.5:1 for text).

#[derive(Clone, Debug)]
pub struct Theme {
    pub name: &'static str,
    pub dark: bool,
    pub bg: &'static str,
    pub text: &'static str,
    /// Secondary text (subtitles, tick labels, annotations).
    pub muted: &'static str,
    pub grid: &'static str,
    pub grid_minor: &'static str,
    pub axis: &'static str,
    /// Reference lines and their labels.
    pub reference: &'static str,
    pub palette: [&'static str; 7],
}

impl Theme {
    pub fn light() -> Self {
        Theme {
            name: "light",
            dark: false,
            bg: "#ffffff",
            text: "#16191d",
            muted: "#4b5563",
            grid: "#e3e6ea",
            grid_minor: "#f0f2f4",
            axis: "#6b7280",
            reference: "#6b7280",
            // Okabe-Ito hues, darkened where the original fails 3:1 on white.
            palette: ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#B87A00", "#6C4AB6", "#5F6672"],
        }
    }
    pub fn dark() -> Self {
        Theme {
            name: "dark",
            dark: true,
            bg: "#111418",
            text: "#eceff4",
            muted: "#a7b0be",
            grid: "#262b33",
            grid_minor: "#1b1f25",
            axis: "#7d8796",
            reference: "#9aa4b2",
            palette: ["#56B4E9", "#E69F00", "#009E73", "#CC79A7", "#F0E442", "#D55E00", "#A992F0"],
        }
    }
    pub fn color(&self, i: usize) -> &'static str {
        self.palette[i % self.palette.len()]
    }
    /// Black or white text that reads best on the given fill.
    pub fn text_on(&self, fill: &str) -> &'static str {
        let l = luminance(parse_hex(fill));
        // contrast with white = 1.05/(l+.05); with near-black(#16191d) = (l+.05)/(0.0095+.05)
        if (l + 0.05) / 0.0595 > 1.05 / (l + 0.05) { "#16191d" } else { "#ffffff" }
    }
}

pub fn parse_hex(s: &str) -> [u8; 3] {
    let s = s.trim_start_matches('#');
    let v = u32::from_str_radix(s, 16).unwrap_or(0);
    [(v >> 16) as u8, (v >> 8) as u8, v as u8]
}

pub fn to_hex(c: [u8; 3]) -> String {
    format!("#{:02x}{:02x}{:02x}", c[0], c[1], c[2])
}

pub fn luminance(c: [u8; 3]) -> f64 {
    let f = |v: u8| {
        let s = v as f64 / 255.0;
        if s <= 0.03928 { s / 12.92 } else { ((s + 0.055) / 1.055).powf(2.4) }
    };
    0.2126 * f(c[0]) + 0.7152 * f(c[1]) + 0.0722 * f(c[2])
}

/// WCAG contrast ratio of two `#rrggbb` colours.
pub fn contrast(a: &str, b: &str) -> f64 {
    let (la, lb) = (luminance(parse_hex(a)), luminance(parse_hex(b)));
    let (hi, lo) = if la > lb { (la, lb) } else { (lb, la) };
    (hi + 0.05) / (lo + 0.05)
}

/// Linear interpolation between colour stops, `t` in 0..1.
pub fn ramp(stops: &[&str], t: f64) -> String {
    let t = t.clamp(0.0, 1.0) * (stops.len() - 1) as f64;
    let i = (t.floor() as usize).min(stops.len() - 2);
    let f = t - i as f64;
    let (a, b) = (parse_hex(stops[i]), parse_hex(stops[i + 1]));
    let mut o = [0u8; 3];
    for k in 0..3 {
        o[k] = (a[k] as f64 + (b[k] as f64 - a[k] as f64) * f).round() as u8;
    }
    to_hex(o)
}

/// Viridis stops: colour-blind safe and monotone in lightness.
pub const VIRIDIS: [&str; 5] = ["#440154", "#3b528b", "#21918c", "#5ec962", "#fde725"];

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn palettes_have_contrast() {
        for th in [Theme::light(), Theme::dark()] {
            for c in th.palette {
                let r = contrast(c, th.bg);
                assert!(r >= 3.0, "{} palette {c} on {} has contrast {r:.2}", th.name, th.bg);
            }
            for (n, c) in [("text", th.text), ("muted", th.muted)] {
                let r = contrast(c, th.bg);
                assert!(r >= 4.5, "{} {n} contrast {r:.2}", th.name);
            }
            assert!(contrast(th.reference, th.bg) >= 3.0);
            assert!(contrast(th.axis, th.bg) >= 3.0);
        }
    }
    #[test]
    fn text_on_picks_readable() {
        let th = Theme::light();
        assert_eq!(th.text_on("#fde725"), "#16191d");
        assert_eq!(th.text_on("#440154"), "#ffffff");
        for t in 0..=10 {
            let c = ramp(&VIRIDIS, t as f64 / 10.0);
            assert!(contrast(th.text_on(&c), &c) >= 4.5, "{c}");
        }
    }
}
