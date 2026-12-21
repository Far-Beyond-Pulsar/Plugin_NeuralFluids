# nf_report notes

Charts, contact sheets and GIFs for README assets. Offline: only `resvg 0.49` (usvg, tiny-skia,
fontdb system fonts) and `image 0.25` (png, gif).

## Use

```
CARGO_TARGET_DIR=D:/cargo-target/nf-sim cargo run -p nf_report --release --offline --bin charts
    [-- --in sim/out/bench --out sim/out/charts --theme light|dark|both --scale 2 --only a,b]
cargo run -p nf_report --release --bin demo_data           # synthetic CSVs -> sim/out/bench_demo
cargo run -p nf_report --release --example sheet -- out.png "Title" 3 a.png b.png c.png
cargo test -p nf_report --release --offline
```

Output: `<recipe>.svg|png` and `<recipe>_dark.svg|png`; PNG is the SVG rasterised at 2x (1920x1080
for the default 960x540). Recipes whose bench is missing are skipped with a message. Recipes:
`step_vs_grid`, `stage_breakdown`, `projection_pareto`, `fps_vs_grid`, `frame_time_stacked`,
`liquid_substep`, `upscaler_pareto`, `mg_convergence`, `dambreak_front`, `step_heatmap`. Input
format: SCHEMA.md.

## Library

`LineChart` (series, log axes, markers, min/max bands, dashed, reference lines with labels,
explicit x ticks), `BarChart` (grouped; `stacked` with totals and direct labels), `Heatmap`
(viridis, value text, colour bar), `ParetoScatter` (frontier staircase, group lines, collision
avoiding labels), `ContactSheet`, `gif_from_frames(frames, GifOptions{delay_ms, repeat, speed})`,
`svg_to_png/svg_to_rgba`. Every chart has `to_svg(&Theme) -> String`; the SVG is deterministic
(numbers are printed with 2 decimals, no timestamps), and so is the PNG.

## Style decisions

* Direct labels (series names at the line ends, stack segment names beside the last bar, group
  names at their first point) instead of legends; only grouped bars get a legend row. Label text is
  the theme text colour next to a colour swatch (palette colours alone do not reach 4.5:1 as text).
* Colour-blind safe: Okabe-Ito hues (darkened for white), plus a different marker shape per series.
  A test checks every palette entry for >= 3:1 against its background, text >= 4.5:1.
* Thousands separators (`10,000`), `1e-5` form outside 1e-3..1e7, units in axis titles.
* Fonts: `Segoe UI, Arial, Helvetica, sans-serif`; fontdb loads system fonts (falls back to the
  Windows font files). On a machine with none of these fonts text will not render; a test fails then.
* Label widths are estimated (`svg::text_width`), not shaped; margins carry ~3% slack.

## Caveats

* "fps vs grid, sim and render stacked": rendered as three fps lines (simulation, render, and
  sim + render from the summed times); the stacked time view is the separate `frame_time_stacked`.
* No JSON input (no `serde_json` in the offline cache); CSV only.
* Overlap check is by eye on the demo images plus automatic label/obstacle avoidance; dense
  Pareto plots can still put a label over the dashed frontier (labels have a halo so stay legible).
* Offline resolution needed `cargo update -p kurbo --precise 0.13.1` (0.13.2 is not in the cache);
  `sim/Cargo.lock` changed accordingly.
* Demo CSVs are invented numbers, not measurements; do not publish the demo images.
