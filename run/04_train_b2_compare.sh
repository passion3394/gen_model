#!/usr/bin/env bash
# Run 1：SiT-B/2 + REPA（默认 GPU 0-3）与 SiT-B/2 基线（默认 GPU 4-7）同时训练，各 200k 步，全局 batch 256。
# 两个任务用不同的 master_port，互不干扰；同名实验重复启动会从最新 checkpoint 续训。
# 额外参数会同时传给两个任务，例如：bash run/04_train_b2_compare.sh --eval-every 5000
# 建议放到 tmux 里，或：nohup bash run/04_train_b2_compare.sh > b2.nohup.log 2>&1 &
set -euo pipefail
source "$(dirname "$0")/env.sh"
STEPS="${STEPS:-200000}"
REPA_GPUS="${REPA_GPUS:-0,1,2,3}"
BASE_GPUS="${BASE_GPUS:-4,5,6,7}"
EXP_REPA="${EXP_REPA:-b2_repa}"
EXP_BASE="${EXP_BASE:-b2_base}"
mkdir -p "$RUNS_DIR"

common=(--data-dir "$DATA_DIR" --results-dir "$RUNS_DIR" --vae "$VAE_PATH" --inception-weights "$INCEPTION_WEIGHTS"
        --model SiT-B/2 --global-batch-size 256 --max-steps "$STEPS")

CUDA_VISIBLE_DEVICES="$REPA_GPUS" $TORCHRUN --nnodes=1 --nproc_per_node="$(count_list "$REPA_GPUS")" \
  --master_addr=127.0.0.1 --master_port="${PORT_REPA:-29511}" \
  "$PROJECT_ROOT/scripts/train.py" "${common[@]}" --exp-name "$EXP_REPA" \
  --repa --dino "$DINO_PATH" --encoder-depth 4 --proj-coeff 0.5 "$@" \
  >> "$RUNS_DIR/$EXP_REPA.stdout.log" 2>&1 &
PID_REPA=$!

CUDA_VISIBLE_DEVICES="$BASE_GPUS" $TORCHRUN --nnodes=1 --nproc_per_node="$(count_list "$BASE_GPUS")" \
  --master_addr=127.0.0.1 --master_port="${PORT_BASE:-29512}" \
  "$PROJECT_ROOT/scripts/train.py" "${common[@]}" --exp-name "$EXP_BASE" --no-repa "$@" \
  >> "$RUNS_DIR/$EXP_BASE.stdout.log" 2>&1 &
PID_BASE=$!

trap 'kill $PID_REPA $PID_BASE 2>/dev/null' INT TERM
echo "$EXP_REPA: pid $PID_REPA, GPUs $REPA_GPUS, log $RUNS_DIR/$EXP_REPA/log.txt"
echo "$EXP_BASE: pid $PID_BASE, GPUs $BASE_GPUS, log $RUNS_DIR/$EXP_BASE/log.txt"
echo "进度：tail -f $RUNS_DIR/$EXP_REPA/log.txt ；报错堆栈在 $RUNS_DIR/*.stdout.log"
set +e
wait "$PID_REPA"; RC_REPA=$?
wait "$PID_BASE"; RC_BASE=$?
echo "$EXP_REPA exit=$RC_REPA, $EXP_BASE exit=$RC_BASE"
[ "$RC_REPA" -eq 0 ] && [ "$RC_BASE" -eq 0 ]
