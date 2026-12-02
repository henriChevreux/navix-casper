#!/usr/bin/env bash
# Start the MinAtar Asterix grid (run_casper.sh) detached: it keeps running after the SSH session
# closes. One worker per GPU in GPUS; the workers share the grid (a run being trained by one is
# skipped by the others), each reserving MEM_GB on its GPU per run (default 0: no reservation). Finished runs (DONE) are
# skipped, so relaunching resumes.
# Worker logs: $RUNS_ROOT/$RUNS_SUBDIR/launch_gpu<g>_<time>.log; per-run logs are each run folder's
# train.log. Other env (METHODS, N_SEEDS, SEED_CHUNK, BUDGET, HEADROOM_GB, TRAIN_ARGS, ...) is
# passed through to run_casper.sh.
# Usage:  GPUS="0 1 2" [K=4] bash tasks/pgx/asterix/launch_casper.sh
#   progress:  tail -f runs/pgx/asterix/k3/launch_gpu*.log
#   stop:      for f in runs/pgx/asterix/k3/launch_gpu*.pid; do kill -- -$(cat $f); done
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"; cd "$ROOT"
RUNS_ROOT="${RUNS_ROOT:-$ROOT/runs}"
GPUS="${GPUS:-0 1 2}"; GPUS="${GPUS//,/ }"
MEM_GB="${MEM_GB:-0}"
K="${K:-3}"; export K
RUNS_SUBDIR="${RUNS_SUBDIR:-pgx/asterix/k$K}"
out="$RUNS_ROOT/$RUNS_SUBDIR"; mkdir -p "$out"
stamp="$(date +%Y%m%d_%H%M%S)"
for g in $GPUS; do
  pidfile="$out/launch_gpu$g.pid"
  if [[ -f "$pidfile" ]] && kill -0 "$(cat "$pidfile")" 2>/dev/null; then
    echo "A worker on GPU $g is already running (pid $(cat "$pidfile")); skipping." >&2
    continue
  fi
  log="$out/launch_gpu${g}_$stamp.log"
  GPU="$g" MEM_GB="$MEM_GB" RUNS_ROOT="$RUNS_ROOT" RUNS_SUBDIR="$RUNS_SUBDIR" \
    setsid nohup bash tasks/pgx/asterix/run_casper.sh > "$log" 2>&1 < /dev/null &
  echo $! > "$pidfile"
  echo "gpu $g -> pid $!  log $log"
  sleep 20  # let the first worker claim its run and reserve its memory before the next one starts
done
echo "progress: tail -f $out/launch_gpu*_$stamp.log"
echo "stop:     for f in $out/launch_gpu*.pid; do kill -- -\$(cat \$f); done"
