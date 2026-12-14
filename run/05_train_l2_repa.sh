#!/usr/bin/env bash
# Run 2：SiT-L/2 + REPA，8 卡，最多 200k 步，测试集 FID 连续 3 次评测（30k 步）没有刷新最好成绩就停。
# 最好的 EMA 权重在 RUNS_DIR/l2_repa/ckpt/best.pt。
#
# 任务在后台运行，与终端脱离：Ctrl+C、关闭或刷新网页终端都不会中断训练，不需要再套 nohup / tmux。
# 脚本先显示启动过程，看到第一条训练步日志后退出。查看进度：bash run/status.sh    停止：bash run/stop.sh l2_repa
set -euo pipefail
source "$(dirname "$0")/env.sh"
source "$(dirname "$0")/launch_lib.sh"
STEPS="${STEPS:-200000}"
GPUS="${GPUS:-0,1,2,3,4,5,6,7}"
EXP="${EXP:-l2_repa}"
PATIENCE="${PATIENCE:-3}"

launch_detached "$EXP" "$GPUS" "${PORT:-29513}" "$PROJECT_ROOT/scripts/train.py" \
  --data-dir "$DATA_DIR" --results-dir "$RUNS_DIR" --exp-name "$EXP" \
  --vae "$VAE_PATH" --inception-weights "$INCEPTION_WEIGHTS" \
  --model SiT-L/2 --repa --dino "$DINO_PATH" --encoder-depth 8 --proj-coeff 0.5 \
  --global-batch-size 256 --max-steps "$STEPS" --early-stop-patience "$PATIENCE" "$@"

trap 'echo; echo "已停止查看，训练仍在后台运行。查看进度：bash run/status.sh"; exit 130' INT
follow_training $((${FOLLOW_MINUTES:-15} * 60)) "$EXP"
