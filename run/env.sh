#!/usr/bin/env bash
# 路径接口：run/*.sh 只从这里取路径，脚本本身不写死任何目录。
# 修改方式（优先级从高到低）：
#   1. 命令前临时指定：FOOD101_ROOT=/mnt/food-101 bash run/01_prepare_data.sh
#   2. cp run/env.local.sh.example run/env.local.sh 后按机器修改（env.local.sh 不入 git）
#   3. 下面的默认值
_THIS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export PROJECT_ROOT="$(dirname "$_THIS_DIR")"
if [ -f "$_THIS_DIR/env.local.sh" ]; then
  # shellcheck disable=SC1091
  source "$_THIS_DIR/env.local.sh"
fi

# ---- 数据集：Food-101 所在目录。布局 auto 会自动识别：
#      imagefolder（train/<类>/*.jpg + test/<类>/*.jpg）、eth（images/ + meta/）、parquet（HF ethz/food101）
export FOOD101_ROOT="${FOOD101_ROOT:-/data/datasets/food-101}"
export FOOD101_LAYOUT="${FOOD101_LAYOUT:-auto}"

# ---- 工作目录：DATA_DIR 放预处理产物（全量约 25 GB），RUNS_DIR 放实验输出（checkpoint、日志、曲线）
export WORK_DIR="${WORK_DIR:-/data/gen_model}"
export DATA_DIR="${DATA_DIR:-$WORK_DIR/data}"
export RUNS_DIR="${RUNS_DIR:-$WORK_DIR/runs}"

# ---- 预训练权重（scripts/download_weights.py 下载到这里；离线服务器直接拷整个目录）
export WEIGHTS_DIR="${WEIGHTS_DIR:-/data/weights}"
export VAE_PATH="${VAE_PATH:-$WEIGHTS_DIR/sd-vae-ft-ema}"
export DINO_PATH="${DINO_PATH:-$WEIGHTS_DIR/dinov2-base}"
export TORCH_HOME="${TORCH_HOME:-$WEIGHTS_DIR/torch}"
export INCEPTION_WEIGHTS="${INCEPTION_WEIGHTS:-$TORCH_HOME/hub/checkpoints/pt_inception-2015-12-05-6726825d.pth}"

# ---- 运行环境
export PYTHON="${PYTHON:-python3}"
export TORCHRUN="${TORCHRUN:-$PYTHON -m torch.distributed.run}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export PYTHONUNBUFFERED=1

gpu_count() {
  local n
  if [ -n "${CUDA_VISIBLE_DEVICES:-}" ]; then
    n=$(echo "$CUDA_VISIBLE_DEVICES" | tr ',' '\n' | grep -c . || true)
  else
    n=$(nvidia-smi -L 2>/dev/null | grep -c '^GPU' || true)
  fi
  if [ "${n:-0}" -gt 0 ]; then echo "$n"; else echo 1; fi
}

count_list() {  # "0,1,2,3" -> 4
  echo "$1" | tr ',' '\n' | grep -c . || true
}

gpu_list() {  # 可见 GPU 的编号列表，如 0,1,2,3,4,5,6,7（设置了 CUDA_VISIBLE_DEVICES 时就用它）
  if [ -n "${CUDA_VISIBLE_DEVICES:-}" ]; then
    echo "$CUDA_VISIBLE_DEVICES"
  else
    seq -s, 0 $(($(gpu_count) - 1))
  fi
}

print_env() {
  echo "PROJECT_ROOT=$PROJECT_ROOT"
  echo "FOOD101_ROOT=$FOOD101_ROOT (layout=$FOOD101_LAYOUT)"
  echo "DATA_DIR=$DATA_DIR"
  echo "RUNS_DIR=$RUNS_DIR"
  echo "VAE_PATH=$VAE_PATH"
  echo "DINO_PATH=$DINO_PATH"
  echo "INCEPTION_WEIGHTS=$INCEPTION_WEIGHTS"
  echo "PYTHON=$PYTHON ($($PYTHON -c 'import torch,sys;print(sys.version.split()[0], "torch", torch.__version__)' 2>/dev/null))"
}
