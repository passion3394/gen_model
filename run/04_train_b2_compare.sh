#!/usr/bin/env bash
# Run 1：SiT-B/2 + REPA（默认 GPU 0-3）与 SiT-B/2 基线（默认 GPU 4-7）同时训练，各 200k 步，全局 batch 256。
#
# 两个任务在后台运行，与终端脱离：Ctrl+C、关闭或刷新网页终端都不会中断训练，不需要再套 nohup / tmux。
# 脚本先显示启动过程，等两个任务都打出第一条训练步日志（约 1–3 分钟）后退出，训练继续在后台进行。
#   查看进度：bash run/status.sh        停止：bash run/stop.sh b2_repa b2_base
# 同名实验再次启动时从最新 checkpoint 续训。额外参数同时传给两个任务，例如：bash run/04_train_b2_compare.sh --eval-every 5000
set -euo pipefail
source "$(dirname "$0")/env.sh"
source "$(dirname "$0")/launch_lib.sh"
STEPS="${STEPS:-200000}"
REPA_GPUS="${REPA_GPUS:-0,1,2,3}"
BASE_GPUS="${BASE_GPUS:-4,5,6,7}"
EXP_REPA="${EXP_REPA:-b2_repa}"
EXP_BASE="${EXP_BASE:-b2_base}"

common=(--data-dir "$DATA_DIR" --results-dir "$RUNS_DIR" --vae "$VAE_PATH" --inception-weights "$INCEPTION_WEIGHTS"
        --model SiT-B/2 --global-batch-size 256 --max-steps "$STEPS")

launch_detached "$EXP_REPA" "$REPA_GPUS" "${PORT_REPA:-29511}" "$PROJECT_ROOT/scripts/train.py" \
  "${common[@]}" --exp-name "$EXP_REPA" --repa --dino "$DINO_PATH" --encoder-depth 4 --proj-coeff 0.5 "$@"
launch_detached "$EXP_BASE" "$BASE_GPUS" "${PORT_BASE:-29512}" "$PROJECT_ROOT/scripts/train.py" \
  "${common[@]}" --exp-name "$EXP_BASE" --no-repa "$@"

trap 'echo; echo "已停止查看，训练仍在后台运行。查看进度：bash run/status.sh"; exit 130' INT
follow_training $((${FOLLOW_MINUTES:-15} * 60)) "$EXP_REPA" "$EXP_BASE"
