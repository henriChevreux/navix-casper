#!/usr/bin/env bash
# Start the NAVIX grid (run_casper.sh) detached: it keeps running after the SSH
# session closes. One worker per GPU in GPUS; the workers share the grid (a run
# being trained by one is skipped by the others), each reserving MEM_GB on its
# GPU per run (default 0: no reservation). Finished runs (DONE) are skipped, so relaunching resumes.
# Worker logs: $RUNS_ROOT/$RUNS_SUBDIR/launch_gpu<g>_<time>.log; per-run logs are each
# run folder's train.log. Other env (TASKS, METHODS, N_SEEDS, SEED_CHUNK, BUDGET,
# HEADROOM_GB, ...) is passed through to run_casper.sh.
# WORKERS_PER_GPU (default 1) starts that many workers on each GPU: NAVIX runs are small (an MLP, 64 seeds
# vmapped), so one run leaves most of an H200 idle and several share it without changing any run's results.
# Usage:  GPUS="1 2" bash tasks/navix/launch_casper.sh
#   progress:  tail -f runs/navix/main/launch_gpu*.log
#   stop:      for f in runs/navix/main/launch_gpu*.pid; do kill -- -$(cat $f); done
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"; cd "$ROOT"
RUNS_ROOT="${RUNS_ROOT:-$ROOT/runs}"
GPUS="${GPUS:-1 2}"; GPUS="${GPUS//,/ }"
MEM_GB="${MEM_GB:-0}"
RUNS_SUBDIR="${RUNS_SUBDIR:-navix/main}"
out="$RUNS_ROOT/$RUNS_SUBDIR"; mkdir -p "$out"
stamp="$(date +%Y%m%d_%H%M%S)"
WORKERS_PER_GPU="${WORKERS_PER_GPU:-1}"
for g in $GPUS; do
 for w in $(seq 1 "$WORKERS_PER_GPU"); do
  tag="gpu$g"; (( w > 1 )) && tag="gpu${g}_w$w"
  pidfile="$out/launch_$tag.pid"
  if [[ -f "$pidfile" ]] && kill -0 "$(cat "$pidfile")" 2>/dev/null; then
    echo "Worker $tag is already running (pid $(cat "$pidfile")); skipping." >&2
    continue
  fi
  log="$out/launch_${tag}_$stamp.log"
  GPU="$g" MEM_GB="$MEM_GB" RUNS_ROOT="$RUNS_ROOT" RUNS_SUBDIR="$RUNS_SUBDIR" \
    setsid nohup bash tasks/navix/run_casper.sh > "$log" 2>&1 < /dev/null &
  echo $! > "$pidfile"
  echo "$tag -> pid $!  log $log"
  sleep 20  # let this worker claim its run and reserve its memory before the next one starts
 done
done
echo "progress: tail -f $out/launch_gpu*_$stamp.log"
echo "stop:     for f in $out/launch_gpu*.pid; do kill -- -\$(cat \$f); done"
