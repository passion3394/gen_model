#!/usr/bin/env bash
# 步骤 2：SD-VAE 编码训练集（原图 + 水平翻转），输出 DATA_DIR/train_latents.npy（约 5 GB）。
# 默认用全部可见 GPU；NGPU=4 bash run/02_encode_latents.sh 可以少用几张。
set -euo pipefail
source "$(dirname "$0")/env.sh"
NGPU="${NGPU:-$(gpu_count)}"
$TORCHRUN --standalone --nproc_per_node="$NGPU" "$PROJECT_ROOT/scripts/encode_latents.py" \
  --data-dir "$DATA_DIR" --vae "$VAE_PATH" "$@"
