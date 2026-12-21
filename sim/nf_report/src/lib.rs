//! Charts (SVG and PNG), contact sheets and GIFs for README assets. No network, no ML.

pub mod axis;
pub mod bar;
pub mod data;
pub mod demo;
pub mod heatmap;
pub mod line;
pub mod pareto;
pub mod recipes;
pub mod recipes_final;
pub mod render;
pub mod sheet;
pub mod svg;
pub mod theme;
pub mod ticks;

pub use bar::{BarChart, BarSeries};
pub use data::Dataset;
pub use heatmap::Heatmap;
pub use line::{LineChart, RefLine, Series};
pub use pareto::{ParetoPoint, ParetoScatter};
pub use render::{svg_to_png, svg_to_rgba};
pub use sheet::{gif_from_frames, ContactSheet, GifOptions};
pub use theme::Theme;
