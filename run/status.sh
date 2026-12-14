#!/usr/bin/env bash
# 查看后台任务：是否在运行、最新训练步（loss、速度、显存、剩余时间）、最近一次评测 FID 和最好 FID；
# 任务已退出但没有正常结束时，打印输出日志的最后几行。最后列出各 GPU 的利用率和显存。
#   bash run/status.sh               # RUNS_DIR 下的全部实验和评测任务
#   bash run/status.sh b2_repa       # 只看指定的
set -uo pipefail
source "$(dirname "$0")/env.sh"
source "$(dirname "$0")/launch_lib.sh"

names=("$@")
if [ ${#names[@]} -eq 0 ]; then
  for d in "$RUNS_DIR"/*/; do
    [ -f "$d/log.txt" ] && names+=("$(basename "$d")")
  done
  for f in "$RUNS_DIR"/eval_*.pid; do
    [ -f "$f" ] && names+=("$(basename "$f" .pid)")
  done
fi
if [ ${#names[@]} -eq 0 ]; then
  echo "RUNS_DIR=$RUNS_DIR 下还没有实验"
  exit 0
fi

re_step='\] step +[0-9]+ \|'
for n in "${names[@]}"; do
  log="$RUNS_DIR/$n/log.txt"
  out=$(job_outlog "$n")
  rcf=$(job_rcfile "$n")
  running=0
  rc=$(cat "$rcf" 2> /dev/null || true)
  if pid=$(job_pid "$n"); then
    st="运行中（进程组 $pid）"
    running=1
  elif [ "$rc" = stopped ]; then
    st="已用 run/stop.sh 停止（再次启动会从最近的 checkpoint 续训）"
  elif [ -n "$rc" ]; then
    st="已退出，退出码 $rc"
  elif [ -f "$(job_pidfile "$n")" ]; then
    st="未在运行（被强制结束，或机器 / 容器重启过）"
  else
    st="未在运行"
  fi
  state=""
  if [ -f "$RUNS_DIR/$n/status.json" ]; then
    state=$($PYTHON -c 'import json, sys
d = json.load(open(sys.argv[1]))
fid = d.get("best_fid")
print(d.get("state"), "，最好 FID", "-" if fid is None else f"{fid:.2f} @ step {d.get(\"best_step\")}")' \
      "$RUNS_DIR/$n/status.json" 2> /dev/null)
  fi
  echo "== $n：$st${state:+；$state}"
  if [ -f "$log" ]; then
    grep -E "$re_step" "$log" | tail -n 1 | sed 's/^/   最新训练步 /'
    grep -F '[eval]' "$log" | tail -n 1 | sed 's/^/   最近评测   /'
  elif [ -f "$out" ]; then
    grep -v -E '^\s*$' "$out" | tail -n 2 | sed 's/^/   /'
  fi
  # 不在运行、也没有正常结束：打印输出日志末尾，通常就是报错
  if [ "$running" = 0 ] && [ "$rc" != 0 ] && [ "$rc" != stopped ] && [[ $state != finished* && $state != early_stopped* ]]; then
    if [ -f "$out" ]; then
      echo "   $out 的最后 15 行："
      tail -n 15 "$out" | sed 's/^/     /'
    fi
  fi
done
if command -v nvidia-smi > /dev/null 2>&1; then
  echo "== GPU（编号, 利用率, 已用显存, 总显存）"
  nvidia-smi --query-gpu=index,utilization.gpu,memory.used,memory.total --format=csv,noheader 2> /dev/null | sed 's/^/   /'
fi
