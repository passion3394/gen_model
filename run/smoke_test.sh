#!/usr/bin/env bash
# 冒烟测试：用 5 类 × 40 张训练图 / 20 张测试图走通全流程，单卡几分钟：
#   准备数据 → VAE 编码 → FID 参考统计量 → SiT-S/2 训练（REPA 与基线各 200 步，含周期评测）
#   → 续训到 300 步 → 最终评测 → 画图。
# 产物在 SMOKE_DIR（默认 /tmp/gen_model_smoke），不碰正式的 WORK_DIR。
# 8 卡服务器上正式训练前：NPROC=8 bash run/smoke_test.sh（检查 NCCL、多卡评测、续训）
# 单卡上模拟 2 个 rank 测多卡逻辑：NPROC=2 DIST_BACKEND=gloo bash run/smoke_test.sh
set -euo pipefail
source "$(dirname "$0")/env.sh"
REAL_WORK_DIR="$WORK_DIR"
export WORK_DIR="${SMOKE_DIR:-/tmp/gen_model_smoke}"
if [ "$(realpath -m "$WORK_DIR")" = "$(realpath -m "$REAL_WORK_DIR")" ]; then
  echo "SMOKE_DIR 不能和正式 WORK_DIR 相同（会覆盖正式的预处理数据）: $WORK_DIR"; exit 1
fi
export DATA_DIR="$WORK_DIR/data"
export RUNS_DIR="$WORK_DIR/runs"
NPROC="${NPROC:-1}"
RUN() { $TORCHRUN --standalone --nproc_per_node="$NPROC" "$@"; }
print_env

echo "== 1/7 prepare"
$PYTHON "$PROJECT_ROOT/scripts/prepare_food101.py" --root "$FOOD101_ROOT" --layout "$FOOD101_LAYOUT" \
  --out-dir "$DATA_DIR" --subset-classes 5 --max-train-per-class 40 --max-test-per-class 20 --workers 8 --overwrite

echo "== 2/7 encode"
RUN "$PROJECT_ROOT/scripts/encode_latents.py" --data-dir "$DATA_DIR" --vae "$VAE_PATH" --batch-size 16

echo "== 3/7 reference stats"
$PYTHON "$PROJECT_ROOT/scripts/compute_ref_stats.py" --data-dir "$DATA_DIR" --split test \
  --inception-weights "$INCEPTION_WEIGHTS" --floor-samples 100
$PYTHON "$PROJECT_ROOT/scripts/compute_ref_stats.py" --data-dir "$DATA_DIR" --split train \
  --inception-weights "$INCEPTION_WEIGHTS" --floor-samples

rm -rf "$RUNS_DIR/smoke_repa" "$RUNS_DIR/smoke_base"
small=(--data-dir "$DATA_DIR" --results-dir "$RUNS_DIR" --vae "$VAE_PATH" --inception-weights "$INCEPTION_WEIGHTS"
       --model SiT-S/2 --global-batch-size 32 --log-every 20 --eval-every 100 --eval-samples 100
       --eval-steps 10 --eval-batch 50 --eval-vae-batch 8 --ckpt-every 100 --keep-ckpts 2 --num-workers 2
       --grid-samples 16)

echo "== 4/7 train SiT-S/2 + REPA (200 steps)"
RUN "$PROJECT_ROOT/scripts/train.py" "${small[@]}" --exp-name smoke_repa --repa --dino "$DINO_PATH" --max-steps 200
echo "== 5/7 train SiT-S/2 baseline (200 steps), then resume REPA run to 300 steps"
RUN "$PROJECT_ROOT/scripts/train.py" "${small[@]}" --exp-name smoke_base --no-repa --max-steps 200
RUN "$PROJECT_ROOT/scripts/train.py" "${small[@]}" --exp-name smoke_repa --repa --dino "$DINO_PATH" --max-steps 300

echo "== 6/7 final eval"
RUN "$PROJECT_ROOT/scripts/sample_fid.py" --ckpt "$RUNS_DIR/smoke_repa/ckpt/best.pt" --data-dir "$DATA_DIR" \
  --vae "$VAE_PATH" --inception-weights "$INCEPTION_WEIGHTS" --num-samples 100 --steps 20 --batch-size 50 \
  --vae-batch 8 --grid 16
RUN "$PROJECT_ROOT/scripts/sample_fid.py" --ckpt "$RUNS_DIR/smoke_base/ckpt/step_0000200.pt" --data-dir "$DATA_DIR" \
  --vae "$VAE_PATH" --inception-weights "$INCEPTION_WEIGHTS" --num-samples 100 --sampler heun --steps 10 \
  --cfg-scale 2.0 --guidance-high 0.7 --dtype bf16 --batch-size 50 --vae-batch 8 --grid 16

echo "== 7/7 plot"
$PYTHON "$PROJECT_ROOT/scripts/plot_curves.py" --runs "$RUNS_DIR/smoke_repa" "$RUNS_DIR/smoke_base" \
  --labels "S/2+REPA" "S/2" --floor-json "$DATA_DIR/fid_ref_test.json" --out "$RUNS_DIR/plots/smoke.png"
echo "smoke test passed: $WORK_DIR"
