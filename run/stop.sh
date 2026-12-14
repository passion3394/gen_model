#!/usr/bin/env bash
# 停止后台任务：bash run/stop.sh b2_repa b2_base；不带参数时列出正在运行的任务。
# 先找出任务的全部进程（包装进程、torchrun、各 rank、DataLoader 子进程），一起发 SIGTERM；
# STOP_TIMEOUT 秒（默认 60）内没退出的再发 SIGKILL，最后确认没有进程残留。
# 之后再启动同名实验会从最近一次 checkpoint 续训（默认每 10k 步一次），之后的进度会丢失。
set -uo pipefail
source "$(dirname "$0")/env.sh"
source "$(dirname "$0")/launch_lib.sh"
TIMEOUT="${STOP_TIMEOUT:-60}"

if [ $# -eq 0 ]; then
  echo "正在运行的任务："
  found=0
  for f in "$RUNS_DIR"/*.pid; do
    [ -f "$f" ] || continue
    n=$(basename "$f" .pid)
    if pid=$(job_pid "$n"); then
      echo "  $n（进程组 $pid）"
      found=1
    fi
  done
  [ "$found" = 1 ] || echo "  （无）"
  echo "用法：bash run/stop.sh <任务名>..."
  exit 0
fi

for n in "$@"; do
  if ! pid=$(job_pid "$n"); then
    echo "[$n] 不在运行"
    continue
  fi
  mapfile -t procs < <(job_tree "$pid")
  echo "[$n] 向 ${#procs[@]} 个进程发送 SIGTERM（进程组 $pid）……"
  kill -TERM "${procs[@]}" 2> /dev/null
  left=()
  for _ in $(seq "$TIMEOUT"); do
    mapfile -t left < <(alive_pids "${procs[@]}")
    [ ${#left[@]} -eq 0 ] && break
    sleep 1
  done
  if [ ${#left[@]} -gt 0 ]; then
    echo "[$n] ${TIMEOUT} 秒内还有 ${#left[@]} 个进程没退出，发送 SIGKILL"
    kill -KILL "${left[@]}" 2> /dev/null
    sleep 2
    mapfile -t left < <(alive_pids "${procs[@]}")
  fi
  if [ ${#left[@]} -gt 0 ]; then
    echo "[$n] 仍有进程没有退出：${left[*]}（ps -o pid,stat,cmd -p ${left[*]// /,} 查看）"
  else
    echo stopped > "$(job_rcfile "$n")"
    echo "[$n] 已停止"
  fi
done
