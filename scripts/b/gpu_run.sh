#!/bin/bash
# Exploratory program B (DEVIATIONS X11+): run a command on one GPU under the shared lock protocol.
# Usage: scripts/b/gpu_run.sh <index 5|6|7, or a comma list such as 5,6> <cmd...>
# With a list, the first GPU that becomes free is used; "@GPU@" in the command is replaced by its index.
# Lock file results/logs/gpu_locks/<uuid>.lock holds the PID; wait while it holds a live PID of another agent.
# If the live holder is another instance of this script (same agent), run alongside it without taking the lock.
cd "$(dirname "$0")/../.."
declare -A U=([5]=GPU-21b34dcc-0659-c023-ebc5-79493108b99a [6]=GPU-7d513fa3-4201-a1b3-7d45-cdd984b56c57 [7]=GPU-3e8744fb-7aff-6a5a-4d03-52ea0ae8b3a4)
IFS=, read -ra C <<< "$1"; shift
mkdir -p results/logs/gpu_locks
own=0; G=""
free_or_mine() {  # 0 = free, 1 = held by this agent, 2 = held by another agent
  local L=$1 alive="" p mine=1
  [ -f "$L" ] || return 0
  for p in $(cat "$L" 2>/dev/null); do kill -0 "$p" 2>/dev/null && alive="$alive $p"; done
  [ -z "$alive" ] && return 0
  for p in $alive; do tr '\0' ' ' < /proc/$p/cmdline 2>/dev/null | grep -q "scripts/b/gpu_run.sh" || mine=0; done
  [ $mine = 1 ] && return 1 || return 2
}
while [ -z "$G" ]; do
  for g in "${C[@]}"; do
    L=results/logs/gpu_locks/${U[$g]}.lock
    free_or_mine "$L"; s=$?
    if [ $s = 1 ]; then G=$g; break; fi
    if [ $s = 0 ]; then
      echo $$ > "$L.$$"; mv -f "$L.$$" "$L"; sleep 1
      if [ "$(cat "$L" 2>/dev/null)" = "$$" ]; then G=$g; own=1; break; fi
    fi
  done
  [ -z "$G" ] && sleep 60
done
L=results/logs/gpu_locks/${U[$G]}.lock
[ $own = 1 ] && trap '[ "$(cat "$L" 2>/dev/null)" = "$$" ] && rm -f "$L"' EXIT
args=(); for a in "$@"; do args+=("${a//@GPU@/$G}"); done
"${args[@]}"
