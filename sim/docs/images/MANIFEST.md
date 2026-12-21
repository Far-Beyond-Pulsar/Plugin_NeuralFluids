# Image manifest

Every file under `sim/docs/images`, with a one-line caption. Numbers come from the final measurement pass (`sim/out/bench_final/*.csv`, method in `sim/nf_final/NOTES.md`): RTX 4090, 9950X3D. `sim ms/step` is the median GPU time of one recorded step (GPU timestamps, one step per submit, so it includes per-submit overhead that the pipelined numbers in the charts do not), from `scenes.csv`. Gas scenes use the Faithful preset; each hero liquid step is 3 sub-steps.

## Animations (`anim/`, 480x270, looping, every frame unless noted, local palette per frame, frame-difference coded)

| file | caption | grid | particles | steps | sim ms/step |
|---|---|---|---|---|---|
| anim/plume_sphere.gif | smoke plume rising past a sphere | 96x160x96 | - | 200 (+40 warm-up) | 2.63 |
| anim/hot_plume_box.gif | hot buoyant plume in a box | 96x160x96 | - | 160 (+0 warm-up) | 2.77 |
| anim/rayleigh_taylor.gif | Rayleigh-Taylor instability, heavy gas over light | 128x128x128 | - | 300 (+0 warm-up) | 2.60 |
| anim/gas_pour.gif | one gas poured through another | 128x80x96 | - | 220 (+0 warm-up) | 1.24 |
| anim/pillar_wind.gif | wind past pillars | 128x48x96 | - | 200 (+220 warm-up) | 0.86 |
| anim/vortex_rings.gif | two vortex rings colliding | 128x96x96 | - | 144 (+0 warm-up) | 1.74 |
| anim/sphere_wake.gif | wake behind a sphere | 128x64x96 | - | 220 (+0 warm-up) | 1.54 |
| anim/hero_ball_splash.gif | ball dropping into a shallow pool | 100x80x64 | 4.49 M | 300 | 18.23 |
| anim/hero_dam_pillars_ramp.gif | dam break through pillars and a ramp | 160x56x64 | 1.47 M | 300 | 7.22 |
| anim/hero_grate_pour.gif | pour through a grate | 96x80x64 | 1.96 M | 400 | 10.59 |
| anim/hero_waterfall_rocks.gif | waterfall over rocks | 128x80x64 | 3.47 M | 500 | 14.68 |
| anim/hero_slosh_tank.gif | sloshing tank | 128x64x48 | 4.50 M | 500 | 16.15 |
| anim/hero_wave_column.gif | wave hitting a column | 160x48x48 | 1.89 M | 400 | 8.34 |
| anim/hero_layers.gif | layered liquids | 96x64x48 | 4.39 M | 400 | 19.26 |

`anim/hero_grate_pour.gif` keeps every second frame (50 of 100) to stay under 2.5 MB; all others keep every frame.

## Debug-view animations (`anim/*_debug.gif`, 800x450, 4-panel: lit render, speed, pressure/slice, height/density)

| file | caption | grid | particles | steps | sim ms/step |
|---|---|---|---|---|---|
| anim/rayleigh_taylor_debug.gif | Rayleigh-Taylor instability, heavy gas over light, debug views | 128x128x128 | - | 300 | 2.60 |
| anim/hero_waterfall_rocks_debug.gif | waterfall over rocks, debug views | 128x80x64 | 3.47 M | 500 | 14.68 |
| anim/hero_ball_splash_debug.gif | ball dropping into a shallow pool, debug views | 100x80x64 | 4.49 M | 300 | 18.23 |

## Debug stills (`debug/`, 960x540)

| file | caption | grid | particles | steps | sim ms/step |
|---|---|---|---|---|---|
| debug/rayleigh_taylor_debug_0099.png | Rayleigh-Taylor instability, heavy gas over light, frame 99 of the recording, debug panels | 128x128x128 | - | 300 | 2.60 |
| debug/plume_sphere_debug_0099.png | smoke plume rising past a sphere, frame 99 of the recording, debug panels | 96x160x96 | - | 200 | 2.63 |
| debug/hero_waterfall_rocks_debug_070.png | waterfall over rocks, frame 70 of the recording, debug panels | 128x80x64 | 3.47 M | 500 | 14.68 |
| debug/hero_ball_splash_debug_030.png | ball dropping into a shallow pool, frame 30 of the recording, debug panels | 100x80x64 | 4.49 M | 300 | 18.23 |

## Charts (`charts/`, light theme; data in `sim/out/bench_final/`)

- charts/dambreak_front.png: dam-break front position vs time against Ritter
- charts/fps_vs_grid.png: sim, render and combined frame rate vs grid size
- charts/frame_rate_model.png: achievable fps with the sim at 30/60/120 Hz and the render every frame
- charts/frame_time_stacked.png: frame time stacked: sim + render
- charts/liquid_render.png: liquid renderer GPU ms vs particle count at 960x540
- charts/liquid_stages.png: liquid sub-step stage breakdown at about 1 M particles
- charts/liquid_substep.png: liquid sub-step ms vs particle count, per preset
- charts/mg_convergence.png: multigrid residual per cycle (constant, layered 1:100, checkerboard 1:100; V and W)
- charts/projection_pareto.png: projection residual vs GPU ms at 64^3
- charts/projection_pareto_128.png: projection residual vs GPU ms at 128^3
- charts/projection_pareto_div.png: max|div|/max|D| vs GPU ms at 64^3
- charts/projection_pareto_div_128.png: max|div|/max|D| vs GPU ms at 128^3
- charts/quality_options.png: opt-in options, step time relative to baseline
- charts/quality_presets.png: quality presets, step time at 64^3 and 128^3
- charts/quality_presets_div.png: quality presets, divergence left
- charts/render_cost.png: volume render GPU ms: plume and smoke ball, 64^3/128^3, 960x540/1920x1080, network on/off
- charts/stage_breakdown.png: per-stage step time at 128^3
- charts/stage_breakdown_64.png: per-stage step time at 64^3
- charts/step_fps_vs_grid.png: gas steps per second vs grid size, pipelined submits
- charts/step_heatmap.png: step time, projection x grid heatmap
- charts/step_vs_grid.png: gas step time vs grid size, per projection (GPU ms, min-max band)
- charts/upscaler_pareto.png: upscaler L1 error vs GPU ms (all frames)
- charts/upscaler_pareto_nowind.png: upscaler L1 error vs GPU ms without wind_pillars
