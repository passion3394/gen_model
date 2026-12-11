#!/usr/bin/env bash
# 步骤 0：下载 SD-VAE、DINOv2-B、FID Inception 权重到 WEIGHTS_DIR 并加载验证（约 0.8 GB）。
# 服务器不能联网时在其他机器上跑，再把 WEIGHTS_DIR 拷到服务器的同一路径（或在 env.local.sh 里改 WEIGHTS_DIR）。
set -euo pipefail
source "$(dirname "$0")/env.sh"
$PYTHON "$PROJECT_ROOT/scripts/download_weights.py" --weights-dir "$WEIGHTS_DIR" --torch-home "$TORCH_HOME" "$@"
