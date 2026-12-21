#!/bin/bash
# The final measurement pass, one group at a time (nothing else may use the GPU). Logs: sim/out/bench_final/logs/<group>.log
# Usage from sim/:  bash nf_final/run_all.sh [group ...]     (default: every group)
export CARGO_TARGET_DIR=${CARGO_TARGET_DIR:-D:/cargo-target/nf-sim}
cd "$(dirname "$0")/.."
mkdir -p out/bench_final/logs
cargo build -p nf_final --release 2>/dev/null
groups=${@:-step stages pareto presets render frame liquid mg dam upres cpu}
for g in $groups; do
  echo "== $g $(date +%T)"
  nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader
  tasklist | grep -i -E 'nf_|cargo|rustc' | grep -v nf_final
  cargo run -p nf_final --release -- $g > out/bench_final/logs/$g.log 2>&1
done
echo "== all done $(date +%T)"
