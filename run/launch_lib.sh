#!/usr/bin/env bash
# 后台任务的公共函数，被 04 / 05 / 06 / status.sh / stop.sh 引用（先 source env.sh 再 source 本文件）。
#
# 长任务用 setsid 放进新的会话和进程组，标准输入接 /dev/null，输出写到 RUNS_DIR/<任务名>.stdout.log，
# 与启动它的终端完全脱离：在终端里按 Ctrl+C、关闭或刷新网页终端都不会中断任务。停止任务用 bash run/stop.sh。
# 每个任务对应 RUNS_DIR 下的三个文件：<任务名>.pid（进程组号）、<任务名>.stdout.log、<任务名>.exitcode（结束时写入）。

declare -A JOB_LOG_OFFSET=() JOB_OUT_OFFSET=()

job_pidfile() { echo "$RUNS_DIR/$1.pid"; }
job_outlog() { echo "$RUNS_DIR/$1.stdout.log"; }
job_rcfile() { echo "$RUNS_DIR/$1.exitcode"; }

# 任务在运行时打印进程组号并返回 0，否则返回 1。
# 要求该进程的命令行里有这个任务的 pid 文件路径，避免 pid 被系统复用后误判；已退出的僵尸进程命令行为空，算不在运行。
job_pid() {
  local f pid cmd
  f=$(job_pidfile "$1")
  [ -s "$f" ] || return 1
  pid=$(cat "$f")
  cmd=$({ tr '\0' ' ' < "/proc/$pid/cmdline"; } 2> /dev/null) || return 1
  [[ $cmd == *"$f"* ]] || return 1
  echo "$pid"
}

# 打印某进程及其全部子孙进程的 pid。torchrun 会把每个 rank 放进单独的会话，按进程组找不全，要按父子关系找。
job_tree() {
  ps -e -o pid=,ppid= | awk -v root="$1" '
    { parent[$1] = $2 }
    END {
      keep[root] = 1
      do {
        changed = 0
        for (p in parent) if (!(p in keep) && (parent[p] in keep)) { keep[p] = 1; changed = 1 }
      } while (changed)
      for (p in keep) print p
    }'
}

# 从给出的 pid 里挑出还活着的（不算僵尸进程）
alive_pids() {
  local p s
  for p in "$@"; do
    s=$(ps -o stat= -p "$p" 2> /dev/null) || continue
    [[ $s == Z* ]] || echo "$p"
  done
}

# 目标 GPU 上已有超过 2 GiB 显存占用时提醒（只提醒，不阻止启动）
warn_busy_gpus() {
  command -v nvidia-smi > /dev/null 2>&1 || return 0
  local busy
  busy=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits 2> /dev/null |
    awk -F', *' -v list=",$1," 'index(list, "," $1 ",") && $2 + 0 > 2048 {printf " GPU%s(%s MiB)", $1, $2}') || true
  if [ -n "$busy" ]; then
    echo "  注意：目标 GPU 上已有显存占用:$busy。可能是之前没退出干净的进程，用 nvidia-smi 确认"
  fi
}

# launch_detached <任务名> <GPU 列表，如 0,1,2,3> <master_port 或 standalone> <python 脚本> [脚本参数...]
# 用 torchrun 在后台启动脚本；同名任务已在运行时不重复启动。
launch_detached() {
  local name=$1 gpus=$2 port=$3 script=$4
  shift 4
  local pidfile outlog pid="" i
  pidfile=$(job_pidfile "$name")
  outlog=$(job_outlog "$name")
  if pid=$(job_pid "$name"); then
    echo "[$name] 已在运行（进程组 $pid），不重复启动；要重启先 bash run/stop.sh $name"
    return 0
  fi
  if ! command -v setsid > /dev/null 2>&1; then
    echo "缺少 setsid 命令（util-linux），无法让任务与终端脱离：apt-get install -y util-linux"
    return 1
  fi
  mkdir -p "$RUNS_DIR"
  rm -f "$pidfile" "$(job_rcfile "$name")"
  local rdzv=(--standalone)
  if [ "$port" != standalone ]; then rdzv=(--nnodes=1 --master_addr=127.0.0.1 --master_port="$port"); fi
  JOB_LOG_OFFSET[$name]=$(stat -c %s "$RUNS_DIR/$name/log.txt" 2> /dev/null || echo 0)
  JOB_OUT_OFFSET[$name]=$(stat -c %s "$outlog" 2> /dev/null || echo 0)
  warn_busy_gpus "$gpus"
  printf '\n===== %s 启动 %s（GPU %s）=====\n' "$(date '+%F %T')" "$name" "$gpus" >> "$outlog"
  # 包装进程先把自己的 pid（= 新会话、新进程组的编号）写进 pid 文件，再运行 torchrun，结束后把退出码写进 exitcode 文件
  CUDA_VISIBLE_DEVICES="$gpus" setsid bash -c 'echo $$ > "$0"; "$@"; rc=$?; echo $rc > "${0%.pid}.exitcode"; exit $rc' \
    "$pidfile" $TORCHRUN "${rdzv[@]}" --nproc_per_node="$(count_list "$gpus")" "$script" "$@" \
    >> "$outlog" 2>&1 < /dev/null &
  for i in $(seq 50); do
    pid=$(job_pid "$name") && break
    sleep 0.2
  done
  if [ -z "$pid" ]; then
    echo "[$name] 启动失败，$outlog 的最后 30 行："
    tail -n 30 "$outlog" | sed 's/^/    /'
    return 1
  fi
  echo "[$name] 已在后台启动：进程组 $pid，GPU $gpus，输出 $outlog"
}

# 打印文件从字节偏移 $2 到当前末尾的内容
_print_since() { tail -c +$(($2 + 1)) "$1" 2> /dev/null | head -c $(($3 - $2)) || true; }

# follow_training <最长秒数> <实验名>...
# 打印各实验本次启动后的 log.txt，直到每个实验都打出第一条训练步日志（启动成功）、进程退出（打印报错）或超时。
# 全部启动成功返回 0。训练进程与终端无关，这段查看随时可以 Ctrl+C。
follow_training() {
  local seconds=$1
  shift
  local deadline=$(($(date +%s) + seconds)) re='\] step +[0-9]+ \|'
  local -A pos=() state=()
  local n log size new pending rc ret=0
  for n in "$@"; do
    pos[$n]=${JOB_LOG_OFFSET[$n]:-0}
    state[$n]=wait
  done
  echo "等待各任务打出第一条训练步日志（通常 1–3 分钟）……按 Ctrl+C 只停止查看，训练继续在后台运行。"
  while :; do
    pending=0
    for n in "$@"; do
      [ "${state[$n]}" = wait ] || continue
      log="$RUNS_DIR/$n/log.txt"
      if [ -f "$log" ]; then
        size=$(stat -c %s "$log")
        if [ "$size" -gt "${pos[$n]}" ]; then
          new=$(_print_since "$log" "${pos[$n]}" "$size")
          pos[$n]=$size
          printf '%s\n' "$new" | sed "s|^|[$n] |"
          if [[ $new =~ $re ]]; then
            state[$n]=ok
            continue
          fi
        fi
      fi
      if ! job_pid "$n" > /dev/null; then
        state[$n]=dead
        rc=$(cat "$(job_rcfile "$n")" 2> /dev/null || echo "?")
        echo "[$n] 进程已退出（退出码 $rc）。$(job_outlog "$n") 的最后 40 行："
        tail -n 40 "$(job_outlog "$n")" | sed 's/^/    /'
        continue
      fi
      pending=1
    done
    [ "$pending" = 1 ] || break
    if [ "$(date +%s)" -ge "$deadline" ]; then
      for n in "$@"; do
        [ "${state[$n]}" = wait ] || continue
        state[$n]=slow
        echo "[$n] $((seconds / 60)) 分钟内没有出现训练步日志，进程仍在运行。$(job_outlog "$n") 的最后 20 行："
        tail -n 20 "$(job_outlog "$n")" | sed 's/^/    /'
      done
      echo "如果一直没有进展，可能卡在 NCCL 初始化或数据读取：先 bash run/stop.sh <实验名>，"
      echo "再 export NCCL_P2P_DISABLE=1（可写进 run/env.local.sh）后重新启动；NCCL_DEBUG=INFO 可以看到通信日志。"
      break
    fi
    sleep 5
  done
  echo
  for n in "$@"; do
    case ${state[$n]} in
      ok) echo "[$n] 启动成功，正在后台训练" ;;
      dead) echo "[$n] 启动失败，报错见上方"; ret=1 ;;
      *) echo "[$n] 还没有出现训练步日志"; ret=1 ;;
    esac
  done
  echo "查看进度：bash run/status.sh    实时日志：tail -f $RUNS_DIR/<实验名>/log.txt    停止：bash run/stop.sh <实验名>"
  return $ret
}

# follow_output <任务名>：打印任务本次启动后的输出，直到进程退出；返回任务的退出码。可以随时 Ctrl+C，任务继续运行。
follow_output() {
  local n=$1 out pos size
  out=$(job_outlog "$n")
  pos=${JOB_OUT_OFFSET[$n]:-0}
  while :; do
    size=$(stat -c %s "$out" 2> /dev/null || echo 0)
    if [ "$size" -gt "$pos" ]; then
      _print_since "$out" "$pos" "$size"
      pos=$size
    fi
    job_pid "$n" > /dev/null || break
    sleep 3
  done
  size=$(stat -c %s "$out" 2> /dev/null || echo 0)
  if [ "$size" -gt "$pos" ]; then _print_since "$out" "$pos" "$size"; fi
  return "$(cat "$(job_rcfile "$n")" 2> /dev/null || echo 1)"
}
