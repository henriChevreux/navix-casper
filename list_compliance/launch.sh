#!/usr/bin/env bash
# Detached workers for list_compliance/run.sh: WORKERS_PER_GPU per GPU (default 1), sharing one queue through the per-run locks.
#   GPUS="0 1 2" bash list_compliance/launch.sh
#   progress: tail -f runs/lists/launch/worker_*.log    status: bash tools/progress.sh runs/lists/<grid>
#   stop:     for f in runs/lists/launch/*.pid; do kill -- -$(cat $f); done
# Every variable of run.sh passes through (GRIDS, METHODS, MODEL, DATA, PY, HEADROOM_GB, ...).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"; cd "$ROOT"
RUNS_ROOT="${RUNS_ROOT:-$ROOT/runs}"; export RUNS_ROOT
GPUS="${GPUS:-0 1 2}"; GPUS="${GPUS//,/ }"; WPG="${WORKERS_PER_GPU:-1}"
out="$RUNS_ROOT/lists/launch"; mkdir -p "$out"; stamp="$(date +%Y%m%d_%H%M%S)"
for g in $GPUS; do
  for i in $(seq 1 "$WPG"); do
    pidfile="$out/gpu${g}_$i.pid"
    if [[ -f "$pidfile" ]] && kill -0 "$(cat "$pidfile")" 2>/dev/null; then echo "worker gpu$g/$i already running; skipping" >&2; continue; fi
    log="$out/worker_gpu${g}_${i}_$stamp.log"
    GPU="$g" setsid nohup bash list_compliance/run.sh > "$log" 2>&1 < /dev/null &
    echo $! > "$pidfile"; echo "gpu $g worker $i -> pid $!  log $log"
    sleep 30   # stagger, so workers claim different runs
  done
done
echo "progress: tail -f $out/worker_*_$stamp.log"
echo "stop:     for f in $out/*.pid; do kill -- -\$(cat \$f); done"
