#!/usr/bin/env bash
# 运行前检查：Python 包、GPU、预训练权重、数据集目录和预处理进度（只读，约 20 秒）。
# 每项打印 [ok] / [FAIL]，FAIL 后面有修复命令；最后提示下一步该跑哪个脚本。
set -euo pipefail
source "$(dirname "$0")/env.sh"
$PYTHON "$PROJECT_ROOT/scripts/check_env.py" --food101-root "$FOOD101_ROOT" --layout "$FOOD101_LAYOUT" \
  --data-dir "$DATA_DIR" --vae "$VAE_PATH" --dino "$DINO_PATH" --inception-weights "$INCEPTION_WEIGHTS" "$@"
