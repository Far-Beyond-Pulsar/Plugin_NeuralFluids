//! The 2x3 debug view: lit volume, density, speed, vorticity, pressure q and divergence, with titles,
//! colour bars and a stats strip. Pixels are drawn on the CPU; text and bars go through `nf_report`'s resvg path.
use crate::colormap::{self, Map};
use crate::fields::Slice;
use image::{Rgba, RgbaImage};
use nf_report::svg::{Anchor, Svg, TextStyle};

pub const PW: u32 = 552;
pub const PH: u32 = 310;
const MARGIN: f64 = 28.0;
const GUT: f64 = 24.0;
const HEAD: f64 = 70.0;
const TITLE_H: f64 = 26.0;
const BAR_BLOCK: f64 = 50.0;
const ROW_GAP: f64 = 16.0;
const FOOT: f64 = 70.0;
pub const W: u32 = (MARGIN * 2.0 + GUT * 2.0) as u32 + 3 * PW;
pub const H: u32 = (MARGIN + HEAD + 2.0 * (TITLE_H + PH as f64 + BAR_BLOCK) + ROW_GAP + FOOT + 14.0) as u32;

const FG: &str = "#e8ecf3";
const DIM: &str = "#8f9aae";

/// Smoothed colour ranges so the bars do not jump from frame to frame.
#[derive(Clone, Debug)]
pub struct Ranges {
    pub density: (f32, f32),
    pub speed: f32,
    pub vort: f32,
    pub q: f32,
    pub init: bool,
}
impl Default for Ranges {
    fn default() -> Self {
        Ranges { density: (0.0, 1.0), speed: 1.0, vort: 1.0, q: 1.0, init: false }
    }
}

pub struct Stats {
    pub scene_title: String,
    pub subtitle: String,
    pub grid: [u32; 3],
    pub solver: String,
    pub dt: f32,
    pub substeps: u32,
    pub step_ms: f64,
    pub render_ms: f64,
    pub t: f32,
    pub frame: u32,
    pub frames: u32,
    pub umax: f32,
    pub div_max: f32,
    pub density_label: String,
    pub speed_hi_floor: f32,
}

fn percentile(v: &[f32], mask: &[bool], p: f32) -> f32 {
    let mut a: Vec<f32> = v.iter().zip(mask).filter(|(x, m)| !**m && x.is_finite()).map(|(x, _)| *x).collect();
    if a.is_empty() {
        return 0.0;
    }
    a.sort_by(|x, y| x.partial_cmp(y).unwrap());
    a[((a.len() - 1) as f32 * p) as usize]
}

impl Ranges {
    pub fn update(&mut self, s: &Slice, density_fixed: Option<(f32, f32)>, speed_floor: f32) {
        let a = |old: f32, new: f32, init: bool| if init { old * 0.9 + new * 0.1 } else { new };
        let sp = (percentile(&s.speed, &s.solid, 0.995) * 1.1).max(speed_floor);
        let vo = (percentile(&s.vort, &s.solid, 0.995) * 1.1).max(1.0);
        let qa: Vec<f32> = s.q.iter().map(|x| x.abs()).collect();
        let q = (percentile(&qa, &s.solid, 0.995) * 1.1).max(1e-4);
        self.speed = a(self.speed, sp, self.init);
        self.vort = a(self.vort, vo, self.init);
        self.q = a(self.q, q, self.init);
        if let Some(d) = density_fixed {
            self.density = d;
        } else {
            let hi = percentile(&s.density, &s.solid, 0.999).max(1e-3);
            self.density = (0.0, a(self.density.1, hi, self.init));
        }
        self.init = true;
    }
}

struct PanelImg {
    img: RgbaImage,
}

/// Draw one slice field into a PW x PH panel, aspect-fit, bilinear, solids grey with an outline.
fn slice_panel(s: &Slice, vals: &[f32], map: Map, norm: &dyn Fn(f32) -> f32) -> PanelImg {
    let mut img = RgbaImage::from_pixel(PW, PH, Rgba([13, 17, 24, 255]));
    let sc = (PW as f32 / s.w as f32).min(PH as f32 / s.h as f32);
    let (iw, ih) = ((s.w as f32 * sc) as u32, (s.h as f32 * sc) as u32);
    let (ox, oy) = ((PW - iw) / 2, (PH - ih) / 2);
    let cell = |px: i32, py: i32| -> (usize, usize) {
        let a = ((px as f32 + 0.5) / sc).floor().clamp(0.0, s.w as f32 - 1.0) as usize;
        let b = (((ih as i32 - 1 - py) as f32 + 0.5) / sc).floor().clamp(0.0, s.h as f32 - 1.0) as usize;
        (a, b)
    };
    let solid_at = |px: i32, py: i32| -> bool {
        let (a, b) = cell(px.clamp(0, iw as i32 - 1), py.clamp(0, ih as i32 - 1));
        s.solid[a + s.w * b]
    };
    for py in 0..ih as i32 {
        for px in 0..iw as i32 {
            let col: [u8; 3];
            if solid_at(px, py) {
                let edge = [(1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (-1, -1), (1, -1), (-1, 1)].iter().any(|(dx, dy)| !solid_at(px + dx, py + dy));
                col = if edge { [176, 188, 208] } else { [46, 52, 66] };
            } else {
                // bilinear over non-solid cells
                let fx = (px as f32 + 0.5) / sc - 0.5;
                let fy = (ih as f32 - 1.0 - py as f32 + 0.5) / sc - 0.5;
                let (x0, y0) = (fx.floor(), fy.floor());
                let (tx, ty) = (fx - x0, fy - y0);
                let mut acc = 0.0;
                let mut wsum = 0.0;
                for (dx, dy, wt) in [(0, 0, (1.0 - tx) * (1.0 - ty)), (1, 0, tx * (1.0 - ty)), (0, 1, (1.0 - tx) * ty), (1, 1, tx * ty)] {
                    let a = (x0 as i32 + dx).clamp(0, s.w as i32 - 1) as usize;
                    let b = (y0 as i32 + dy).clamp(0, s.h as i32 - 1) as usize;
                    if !s.solid[a + s.w * b] {
                        acc += vals[a + s.w * b] * wt;
                        wsum += wt;
                    }
                }
                let v = if wsum > 1e-6 { acc / wsum } else { 0.0 };
                col = map(norm(v));
            }
            img.put_pixel(ox + px as u32, oy + py as u32, Rgba([col[0], col[1], col[2], 255]));
        }
    }
    PanelImg { img }
}

fn fmt(v: f32) -> String {
    let a = v.abs();
    if a == 0.0 {
        "0".into()
    } else if a >= 100.0 {
        format!("{:.0}", v)
    } else if a >= 10.0 {
        format!("{:.0}", v)
    } else if a >= 1.0 {
        format!("{:.1}", v).trim_end_matches('0').trim_end_matches('.').to_string()
    } else if a >= 0.01 {
        format!("{:.2}", v).trim_end_matches('0').trim_end_matches('.').to_string()
    } else {
        format!("{:.0e}", v).replace("e-0", "e-").replace("e0", "e")
    }
}

fn nice_ticks(lo: f32, hi: f32, n: usize) -> Vec<f32> {
    nf_report::ticks::nice_ticks(lo as f64, hi as f64, n).into_iter().map(|v| v as f32).collect()
}

struct Bar {
    map: Map,
    lo: f32,
    hi: f32,
    /// tick positions in 0..1 with labels
    ticks: Vec<(f32, String)>,
}

fn draw_bar(img: &mut RgbaImage, x: u32, y: u32, w: u32, h: u32, map: Map) {
    for i in 0..w {
        let c = map(i as f32 / (w - 1) as f32);
        for j in 0..h {
            img.put_pixel(x + i, y + j, Rgba([c[0], c[1], c[2], 255]));
        }
    }
}

pub struct Inputs<'a> {
    pub volume: &'a RgbaImage,
    pub slice: &'a Slice,
    pub ranges: &'a Ranges,
    pub stats: &'a Stats,
}

/// Compose the full 2x3 image.
pub fn compose(inp: &Inputs) -> RgbaImage {
    let (s, r, st) = (inp.slice, inp.ranges, inp.stats);
    let mut img = RgbaImage::from_pixel(W, H, Rgba([10, 13, 19, 255]));
    let mut svg = Svg::new(W as f64, H as f64, "none");

    // header
    svg.text(MARGIN, MARGIN + 24.0, &st.scene_title, &TextStyle::new(27.0, FG).bold());
    svg.text(MARGIN, MARGIN + 48.0, &st.subtitle, &TextStyle::new(14.5, DIM));
    svg.text(W as f64 - MARGIN, MARGIN + 24.0, "nf_solver  +  nf_render  (GPU, headless)", &TextStyle::new(14.5, DIM).anchor(Anchor::End));

    struct P {
        title: String,
        bar: Option<Bar>,
        img: RgbaImage,
    }
    let mut panels: Vec<P> = Vec::new();
    panels.push(P { title: "Lit volume".into(), bar: None, img: inp.volume.clone() });

    let (dlo, dhi) = r.density;
    let dmap: Map = colormap::inferno;
    let dn = move |v: f32| (v - dlo) / (dhi - dlo).max(1e-6);
    panels.push(P {
        title: st.density_label.clone(),
        bar: Some(Bar { map: dmap, lo: dlo, hi: dhi, ticks: nice_ticks(dlo, dhi, 4).iter().map(|&t| ((t - dlo) / (dhi - dlo), fmt(t))).collect() }),
        img: slice_panel(s, &s.density, dmap, &dn).img,
    });
    let sh = r.speed;
    let smap: Map = colormap::viridis;
    panels.push(P {
        title: "Speed |u|  [m/s]".into(),
        bar: Some(Bar { map: smap, lo: 0.0, hi: sh, ticks: nice_ticks(0.0, sh, 4).iter().map(|&t| (t / sh, fmt(t))).collect() }),
        img: slice_panel(s, &s.speed, smap, &|v| v / sh).img,
    });
    let vh = r.vort;
    let vmap: Map = colormap::magma;
    panels.push(P {
        title: "Vorticity |curl u|  [1/s]".into(),
        bar: Some(Bar { map: vmap, lo: 0.0, hi: vh, ticks: nice_ticks(0.0, vh, 4).iter().map(|&t| (t / vh, fmt(t))).collect() }),
        img: slice_panel(s, &s.vort, vmap, &|v| v / vh).img,
    });
    let qh = r.q;
    let qmap: Map = colormap::diverging;
    panels.push(P {
        title: "Pressure q = -dt/dx p  [m/s]".into(),
        bar: Some(Bar { map: qmap, lo: -qh, hi: qh, ticks: nice_ticks(-qh, qh, 4).iter().map(|&t| (0.5 + 0.5 * t / qh, fmt(t))).collect() }),
        img: slice_panel(s, &s.q, qmap, &|v| 0.5 + 0.5 * v / qh).img,
    });
    let (l0, l1) = (-3.0f32, 1.0f32);
    let divmap: Map = colormap::turbo_like;
    panels.push(P {
        title: "Divergence |div u|  [1/s], log".into(),
        bar: Some(Bar {
            map: divmap,
            lo: l0,
            hi: l1,
            ticks: (-3..=1).map(|k| ((k as f32 - l0) / (l1 - l0), format!("1e{}", k).replace("e-", "e\u{2212}"))).collect(),
        }),
        img: slice_panel(s, &s.div, divmap, &|v| (v.max(1e-9).log10() - l0) / (l1 - l0)).img,
    });

    for (i, p) in panels.iter().enumerate() {
        let (col, row) = ((i % 3) as f64, (i / 3) as f64);
        let x = MARGIN + col * (PW as f64 + GUT);
        let y = MARGIN + HEAD + row * (TITLE_H + PH as f64 + BAR_BLOCK + ROW_GAP);
        svg.text(x, y + 18.0, &p.title, &TextStyle::new(16.0, FG).bold());
        let (ix, iy) = (x as u32, (y + TITLE_H) as u32);
        for yy in 0..PH {
            for xx in 0..PW {
                img.put_pixel(ix + xx, iy + yy, *p.img.get_pixel(xx, yy));
            }
        }
        svg.raw(&format!(
            "<rect x=\"{}\" y=\"{}\" width=\"{}\" height=\"{}\" fill=\"none\" stroke=\"#2b3342\" stroke-width=\"1\"/>\n",
            ix as f64 - 0.5,
            iy as f64 - 0.5,
            PW + 1,
            PH + 1
        ));
        if let Some(b) = &p.bar {
            let by = iy + PH + 10;
            draw_bar(&mut img, ix, by, PW, 11, b.map);
            svg.raw(&format!(
                "<rect x=\"{}\" y=\"{}\" width=\"{}\" height=\"12\" fill=\"none\" stroke=\"#4a5468\" stroke-width=\"1\"/>\n",
                ix as f64 - 0.5,
                by as f64 - 0.5,
                PW + 1
            ));
            for (t, label) in &b.ticks {
                let tx = ix as f64 + 0.5 + (*t as f64) * (PW as f64 - 1.0);
                svg.line(tx, by as f64 + 11.0, tx, by as f64 + 16.0, "#8f9aae", 1.0, None);
                let anc = if *t <= 0.001 { Anchor::Start } else if *t >= 0.999 { Anchor::End } else { Anchor::Middle };
                svg.text(tx, by as f64 + 30.0, label, &TextStyle::new(13.0, FG).anchor(anc));
            }
            let _ = (b.lo, b.hi);
        }
    }

    // footer
    let fy = MARGIN + HEAD + 2.0 * (TITLE_H + PH as f64 + BAR_BLOCK) + ROW_GAP + 18.0;
    svg.rect(MARGIN, fy - 22.0, W as f64 - 2.0 * MARGIN, FOOT - 6.0, "#121722");
    svg.line(MARGIN, fy - 22.0, W as f64 - 2.0 * MARGIN + MARGIN, fy - 22.0, "#2b3342", 1.0, None);
    let cells = st.grid[0] as f64 * st.grid[1] as f64 * st.grid[2] as f64;
    let l1 = format!("grid {}\u{00d7}{}\u{00d7}{}  ({:.2} M cells)   {}   dt {:.1} ms   substeps {}", st.grid[0], st.grid[1], st.grid[2], cells / 1e6, st.solver, st.dt * 1000.0, st.substeps);
    let l2 = format!(
        "step {:.2} ms   render {:.1} ms   max|u| {:.2} m/s   max|div| {:.2} 1/s   slice {}",
        st.step_ms, st.render_ms, st.umax, st.div_max, "mid-plane"
    );
    svg.text(MARGIN + 16.0, fy - 2.0, &l1, &TextStyle::new(15.0, FG));
    svg.text(MARGIN + 16.0, fy + 20.0, &l2, &TextStyle::new(15.0, FG).bold());
    svg.text(W as f64 - MARGIN - 16.0, fy - 2.0, &format!("t = {:.2} s", st.t), &TextStyle::new(17.0, FG).bold().anchor(Anchor::End));
    svg.text(W as f64 - MARGIN - 16.0, fy + 20.0, &format!("frame {}/{}", st.frame + 1, st.frames), &TextStyle::new(14.0, DIM).anchor(Anchor::End));

    let overlay = nf_report::svg_to_rgba(&svg.finish(), 1.0).expect("overlay");
    for (dst, src) in img.pixels_mut().zip(overlay.pixels()) {
        let a = src[3] as f32 / 255.0;
        if a > 0.0 {
            for c in 0..3 {
                dst[c] = (dst[c] as f32 * (1.0 - a) + src[c] as f32 * a + 0.5) as u8;
            }
        }
    }
    img
}
