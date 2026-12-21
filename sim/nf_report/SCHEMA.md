# Benchmark CSV schema (long format)

One header line, then one measurement per line. `charts` reads every `*.csv` in `sim/out/bench/`
(or the file/dir given by `--in`) and merges them. Lines starting with `#` and blank lines are skipped.

```
bench,scene,variant,metric,value,unit
step_vs_grid,multigrid,n128,grid_n,128,cells
step_vs_grid,multigrid,n128,ms_median,2.4,ms
```

| column | meaning |
|---|---|
| `bench` | which chart family the row belongs to (table below) |
| `scene` | the series / group / category (projection kind, solver, run name, component) |
| `variant` | the point within a series (grid size, setting, cycle, stage); also an ordering-free label |
| `metric` | the quantity: `ms_median`, `ms_min`, `ms_max`, `grid_n`, `particles`, `residual_rel`, `error`, `cycle`, `t`, `x_front` |
| `value` | a finite number |
| `unit` | free text (`ms`, `cells`, `s`, `m`, ...); may be empty; only shown where a chart uses it |

Rows with the same (`bench`, `scene`, `variant`) form one **record**: their metrics are one data
point. x values come from a metric (`grid_n`, `particles`, `cycle`, `t`), never from parsing the
`variant` text, so `variant` can be anything stable (`n128`, `c3`, `20 iters`). Series order is the
order of first appearance in the files; points are sorted by their x metric. Fields with commas are
quoted RFC-4180 style. Extra benches and metrics are ignored.

## Benches and the recipe that reads each

| bench | recipe(s) | scene | variant | metrics |
|---|---|---|---|---|
| `step_vs_grid` | `step_vs_grid`, `step_heatmap` | projection kind (`jacobi`, `rbgs`, `multigrid`, `neural`) | `n<grid>` | `grid_n`, `ms_median`, optional `ms_min`, `ms_max` (band) |
| `stage_breakdown` | `stage_breakdown` | projection kind (one bar each, at 128^3) | stage (`advect`, `project`, ...) | `ms_median` |
| `projection_pareto` | `projection_pareto` | method (`jacobi`, `rbgs`, `multigrid`, `neural`) | setting (`20 iters`, `2 cycles`) | `ms_median`, `residual_rel` |
| `fps_vs_grid` | `fps_vs_grid`, `frame_time_stacked` | `sim` or `render` | `n<grid>` | `grid_n`, `ms_median` (fps = 1000 / ms; Sim + render adds the two) |
| `liquid_substep` | `liquid_substep` | liquid scene | `p<count>` | `particles`, `ms_median` |
| `upscaler_pareto` | `upscaler_pareto` | upscaler method | setting (`x2 small`) | `ms_median`, `error` |
| `mg_convergence` | `mg_convergence` | cycle type (`vcycle`, `wcycle`, `fmg`) | `c<k>` | `cycle`, `residual_rel` |
| `dambreak_front` | `dambreak_front` | run name; a scene containing `analytic` is drawn dashed | `t<k>` | `t` (s), `x_front` (m) |

Scene/variant names are shown prettified (`rbgs` -> RBGS, `water_honey` -> Water honey). To plot a
new quantity, add a recipe in `src/recipes.rs` and a row here.

## Demo data

`cargo run -p nf_report --release --bin demo_data` writes synthetic (made-up, formula-generated)
CSVs to `sim/out/bench_demo/`; `charts --in out/bench_demo --out out/charts_demo` renders them.
