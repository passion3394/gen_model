#!/usr/bin/env bash
# 在训练集里找与生成样本最相似的图，并排拼图，检查模型是否“背下”了训练图（单卡，前台运行）。
# 输入是 06_eval.sh 保存的拼图和结果 json，默认 RUNS_DIR/$RUN/vis/${TAG}_grid.png 和 ${TAG}.json，例如先生成：
#   GPUS=0 RUN=b2_repa bash run/06_eval.sh --num-samples 64 --cfg-scale 4.0 --tag cfg4 --out-dir "$RUNS_DIR/b2_repa/vis"
# 再运行：
#   RUN=b2_repa bash run/08_nearest_train.sh
#   RUN=b2_base bash run/08_nearest_train.sh
#   RUN=b2_repa bash run/08_nearest_train.sh --feature inception --topk 8     # 换成 Inception 特征、每张显示 8 张
#   RUN=b2_repa TAG=best_ema_sde250_cfg1_n25250 SRC_DIR="$RUNS_DIR/b2_repa/eval" bash run/08_nearest_train.sh   # 06 默认输出的拼图
#   CUDA_VISIBLE_DEVICES=3 RUN=b2_repa bash run/08_nearest_train.sh          # 指定 GPU（默认第 0 张可见 GPU）
# 第一次运行要给 75,750 张训练图提特征（单卡几分钟），缓存到 DATA_DIR/nn_train_<特征>.npy，之后几秒钟。
# 结果在 SRC_DIR/${TAG}_nn_<特征>/：row1.jpg … row8.jpg（第 r 张对应拼图第 r 行，每行最左是生成图，
# 右边是最相似的训练图）、summary.txt（先看这个）、nn.json。
set -euo pipefail
source "$(dirname "$0")/env.sh"
RUN="${RUN:?请指定 RUN=实验名，例如 RUN=b2_repa}"
TAG="${TAG:-cfg4}"
SRC_DIR="${SRC_DIR:-$RUNS_DIR/$RUN/vis}"
GRID="$SRC_DIR/${TAG}_grid.png"
if [ ! -f "$GRID" ]; then
  echo "找不到 $GRID。先生成样本，例如："
  echo "  GPUS=0 RUN=$RUN bash run/06_eval.sh --num-samples 64 --cfg-scale 4.0 --tag $TAG --out-dir \"$SRC_DIR\""
  exit 1
fi
$PYTHON "$PROJECT_ROOT/scripts/nearest_train.py" --grid "$GRID" --data-dir "$DATA_DIR" \
  --dino "$DINO_PATH" --inception-weights "$INCEPTION_WEIGHTS" "$@"
