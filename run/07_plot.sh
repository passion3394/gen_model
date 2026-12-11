#!/usr/bin/env bash
# 画 FID / 损失曲线并输出收敛对比表（训练途中也可以随时跑）。输出在 RUNS_DIR/plots/。
set -euo pipefail
source "$(dirname "$0")/env.sh"
OUT="$RUNS_DIR/plots"
FLOOR=()
[ -f "$DATA_DIR/fid_ref_test.json" ] && FLOOR=(--floor-json "$DATA_DIR/fid_ref_test.json")

if [ -d "$RUNS_DIR/b2_repa" ] && [ -d "$RUNS_DIR/b2_base" ]; then
  $PYTHON "$PROJECT_ROOT/scripts/plot_curves.py" --runs "$RUNS_DIR/b2_repa" "$RUNS_DIR/b2_base" \
    --labels "SiT-B/2+REPA" "SiT-B/2" ${FLOOR[@]+"${FLOOR[@]}"} --out "$OUT/b2_compare.png"
fi
if [ -d "$RUNS_DIR/l2_repa" ]; then
  runs=("$RUNS_DIR/l2_repa"); labels=("SiT-L/2+REPA")
  [ -d "$RUNS_DIR/b2_repa" ] && runs+=("$RUNS_DIR/b2_repa") && labels+=("SiT-B/2+REPA")
  [ -d "$RUNS_DIR/b2_base" ] && runs+=("$RUNS_DIR/b2_base") && labels+=("SiT-B/2")
  $PYTHON "$PROJECT_ROOT/scripts/plot_curves.py" --runs "${runs[@]}" --labels "${labels[@]}" \
    ${FLOOR[@]+"${FLOOR[@]}"} --out "$OUT/all_runs.png"
fi
