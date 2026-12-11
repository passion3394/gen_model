#!/usr/bin/env bash
# Run 2：SiT-L/2 + REPA，8 卡，最多 200k 步，测试集 FID 连续 3 次评测（30k 步）没有刷新最好成绩就停。
# 最好的 EMA 权重在 RUNS_DIR/l2_repa/ckpt/best.pt。
# 建议放到 tmux 里，或：nohup bash run/05_train_l2_repa.sh > l2.nohup.log 2>&1 &
set -euo pipefail
source "$(dirname "$0")/env.sh"
STEPS="${STEPS:-200000}"
GPUS="${GPUS:-0,1,2,3,4,5,6,7}"
EXP="${EXP:-l2_repa}"
PATIENCE="${PATIENCE:-3}"
mkdir -p "$RUNS_DIR"

CUDA_VISIBLE_DEVICES="$GPUS" $TORCHRUN --nnodes=1 --nproc_per_node="$(count_list "$GPUS")" \
  --master_addr=127.0.0.1 --master_port="${PORT:-29513}" \
  "$PROJECT_ROOT/scripts/train.py" --data-dir "$DATA_DIR" --results-dir "$RUNS_DIR" --exp-name "$EXP" \
  --vae "$VAE_PATH" --inception-weights "$INCEPTION_WEIGHTS" \
  --model SiT-L/2 --repa --dino "$DINO_PATH" --encoder-depth 8 --proj-coeff 0.5 \
  --global-batch-size 256 --max-steps "$STEPS" --early-stop-patience "$PATIENCE" "$@" \
  2>&1 | tee -a "$RUNS_DIR/$EXP.stdout.log"
