# nf_final: how the final numbers were taken

`cargo run -p nf_final --release -- <group>` (groups: step stages pareto presets render frame liquid mg dam upres scenes; `bash nf_final/run_all.sh`). Charts: `cargo run -p nf_report --release --bin charts -- --in out/bench_final --out docs/images/charts --theme light`. Assets: `cargo run -p nf_final --release --bin assets -- all`.
- GPU time = timestamp queries (`nf_core::GpuTimer`); `ms_pipelined` = wall clock of pipelined submits with no per-step sync.
- Before each group/grid a probe waits (up to 8 s) for nvidia-smi utilisation < 5 %; the value is in each CSV (`gpu_util_before/after`). Desktop apps keep the idle GPU at 2-5 %, with spikes to 20-30 %; a group whose rounds disagree by more than 10 % carries `round_spread`.
- Rounds alternate A,B,A,B; median/p95 are means over rounds, min is the min, max the max, `ms_median_best_round` the lowest round median.
