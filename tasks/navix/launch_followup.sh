#!/usr/bin/env bash
# Gradient-cosine probe on NAVIX (models/rule_grads.py, tools/grad_probe_report.py), detached: ruleheadA1 with --grad-probe true,
# 16 seeds x 2M steps, on all 10 tasks, into runs/navix/probe.  Report: python3 tools/grad_probe_report.py runs/navix/probe
# Env: GPUS ("0 1 2"), WORKERS_PER_GPU (3), METHODS (ruleheadA1), N_SEEDS (16), BUDGET (2000000), MEM_GB, HEADROOM_GB, DRY_RUN, FORCE.
#   smoke test first: SMOKE=1 bash tasks/navix/launch_followup.sh      stop: for f in runs/navix/followup_launch/*.pid; do kill -- -$(cat $f); done
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"; cd "$ROOT"
RUNS_ROOT="${RUNS_ROOT:-$ROOT/runs}"
GPUS="${GPUS:-0 1 2}"; GPUS="${GPUS//,/ }"; WORKERS_PER_GPU="${WORKERS_PER_GPU:-3}"
TASKS_ALL="LavaCrossingS9N2 Fetch LavaCrossingS9N1 GoToDoor FrozenObstacles DynamicObstaclesRandom DynamicObstacles16Random LavaGap DynamicObstacles DistShift"
export RUNS_ROOT K=2 MEM_GB="${MEM_GB:-0}" HEADROOM_GB="${HEADROOM_GB:-4}"

if [[ "${SMOKE:-0}" == 1 ]]; then
  g="${GPUS%% *}"
  for t in LavaCrossingS9N2 Fetch; do
    GPU="$g" TASKS="$t" METHODS="ruleheadA1" N_SEEDS=2 SEED_CHUNK=2 BUDGET=200000 TRAIN_ARGS="--grad-probe true" \
      RUNS_SUBDIR=navix/probe_smoke FORCE=1 bash tasks/navix/run_casper.sh
  done
  python3 tools/grad_probe_report.py "$RUNS_ROOT/navix/probe_smoke"
  exit
fi

export METHODS="${METHODS:-ruleheadA1}" N_SEEDS="${N_SEEDS:-16}" BUDGET="${BUDGET:-2000000}"; export SEED_CHUNK="${SEED_CHUNK:-$N_SEEDS}"
JOBS="RUNS_SUBDIR=navix/probe TRAIN_ARGS='--grad-probe true' TASKS='$TASKS_ALL' bash tasks/navix/run_casper.sh"
out="$RUNS_ROOT/navix/followup_launch"; mkdir -p "$out"; stamp="$(date +%Y%m%d_%H%M%S)"
echo "probe | methods: $METHODS | $N_SEEDS seeds x $BUDGET steps | GPUs $GPUS x $WORKERS_PER_GPU workers"
for g in $GPUS; do
  for w in $(seq 1 "$WORKERS_PER_GPU"); do
    tag="probe_gpu${g}_w$w"; pidfile="$out/$tag.pid"
    if [[ -f "$pidfile" ]] && kill -0 "$(cat "$pidfile")" 2>/dev/null; then echo "worker $tag running; skipping" >&2; continue; fi
    log="$out/worker_${tag}_$stamp.log"
    GPU="$g" setsid nohup bash -c "$JOBS" > "$log" 2>&1 < /dev/null &
    echo $! > "$pidfile"; echo "$tag -> pid $!  log $log"; sleep 20
  done
done
echo "progress: tail -f $out/worker_*_$stamp.log"
