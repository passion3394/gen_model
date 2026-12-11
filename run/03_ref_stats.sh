#!/usr/bin/env bash
# 步骤 3：FID 参考统计量。
#   fid_ref_test.npz  测试集 25,250 张（训练中的 FID 和最终 FID 都对它算），并算 10k / 25,250 张真实训练图的 FID 下限
#   fid_ref_train.npz 训练集 75,750 张（只在最终评测里对照，用来看模型是否在背训练图）
set -euo pipefail
source "$(dirname "$0")/env.sh"
$PYTHON "$PROJECT_ROOT/scripts/compute_ref_stats.py" --data-dir "$DATA_DIR" --split test \
  --inception-weights "$INCEPTION_WEIGHTS" "$@"
$PYTHON "$PROJECT_ROOT/scripts/compute_ref_stats.py" --data-dir "$DATA_DIR" --split train --floor-samples \
  --inception-weights "$INCEPTION_WEIGHTS"
