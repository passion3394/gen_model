#!/usr/bin/env bash
# 最终评测：25,250 张样本、SDE 250 步、默认不用 CFG，报告对测试集和训练集的 FID。
#   RUN=b2_repa bash run/06_eval.sh                        # 用 best.pt（EMA）
#   RUN=b2_base WHICH=latest bash run/06_eval.sh           # 用最新的 step_*.pt
#   RUN=l2_repa bash run/06_eval.sh --cfg-scale 1.8 --guidance-high 0.7   # 加 CFG（REPA 论文的最佳设置）
#   GPUS=0,1,2,3 RUN=b2_repa bash run/06_eval.sh           # 只用部分 GPU（默认全部可见 GPU）
# 评测在后台运行（与终端脱离），脚本实时显示进度直到结束；中途 Ctrl+C 只停止查看，评测继续。
# 结果在 RUNS_DIR/$RUN/eval/*.json 和 *_grid.png。
set -euo pipefail
source "$(dirname "$0")/env.sh"
source "$(dirname "$0")/launch_lib.sh"
RUN="${RUN:?请指定 RUN=实验名，例如 RUN=b2_repa}"
WHICH="${WHICH:-best}"
GPUS="${GPUS:-$(gpu_list)}"
CKPT_DIR="$RUNS_DIR/$RUN/ckpt"
if [ "$WHICH" = "latest" ]; then
  CKPT="$(ls "$CKPT_DIR"/step_*.pt 2> /dev/null | sort | tail -n 1 || true)"
else
  CKPT="$CKPT_DIR/$WHICH.pt"
fi
[ -f "$CKPT" ] || { echo "找不到 checkpoint: $CKPT"; exit 1; }
NAME="eval_$RUN"
launch_detached "$NAME" "$GPUS" standalone "$PROJECT_ROOT/scripts/sample_fid.py" --ckpt "$CKPT" \
  --data-dir "$DATA_DIR" --vae "$VAE_PATH" --inception-weights "$INCEPTION_WEIGHTS" "$@"
trap 'echo; echo "已停止查看，评测仍在后台运行。进度：bash run/status.sh $NAME，结果写到 $RUNS_DIR/$RUN/eval/"; exit 130' INT
follow_output "$NAME"
