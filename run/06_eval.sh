#!/usr/bin/env bash
# 最终评测：25,250 张样本、SDE 250 步、默认不用 CFG，报告对测试集和训练集的 FID。
#   RUN=b2_repa bash run/06_eval.sh                        # 用 best.pt（EMA）
#   RUN=b2_base WHICH=latest bash run/06_eval.sh           # 用最新的 step_*.pt
#   RUN=l2_repa bash run/06_eval.sh --cfg-scale 1.8 --guidance-high 0.7   # 加 CFG（REPA 论文的最佳设置）
# 结果在 RUNS_DIR/$RUN/eval/*.json 和 *_grid.png。
set -euo pipefail
source "$(dirname "$0")/env.sh"
RUN="${RUN:?请指定 RUN=实验名，例如 RUN=b2_repa}"
WHICH="${WHICH:-best}"
NGPU="${NGPU:-$(gpu_count)}"
CKPT_DIR="$RUNS_DIR/$RUN/ckpt"
if [ "$WHICH" = "latest" ]; then
  CKPT="$(ls "$CKPT_DIR"/step_*.pt 2>/dev/null | sort | tail -n 1 || true)"
else
  CKPT="$CKPT_DIR/$WHICH.pt"
fi
[ -f "$CKPT" ] || { echo "找不到 checkpoint: $CKPT"; exit 1; }
$TORCHRUN --standalone --nproc_per_node="$NGPU" "$PROJECT_ROOT/scripts/sample_fid.py" --ckpt "$CKPT" \
  --data-dir "$DATA_DIR" --vae "$VAE_PATH" --inception-weights "$INCEPTION_WEIGHTS" "$@"
