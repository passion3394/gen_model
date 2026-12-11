#!/usr/bin/env bash
# 步骤 1：Food-101 原图 → ADM 中心裁剪 256×256 uint8 数组（DATA_DIR 下约 20 GB）。
# 额外参数原样传给 prepare_food101.py，例如 --workers 64、--overwrite。
set -euo pipefail
source "$(dirname "$0")/env.sh"
print_env
$PYTHON "$PROJECT_ROOT/scripts/prepare_food101.py" --root "$FOOD101_ROOT" --layout "$FOOD101_LAYOUT" \
  --out-dir "$DATA_DIR" "$@"
