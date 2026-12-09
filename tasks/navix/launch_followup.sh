#!/usr/bin/env bash
# Follow-ups to the alpha-shared rule head on NAVIX, detached.
#   MODE=grid  (default) beta term and separate clipping, into the existing grids next to the baselines:
#        ruleheadB<β>/ruleheadS<β>  alpha 0.1 + β x CASPER-k-L restoration / SL on the task logits
#        ruleheadBZ<β>              the same with alpha = 0 (pure logit channel);  ruleheadAC<α> alpha-shared, clipped per head
#        navix/main tasks then navix/modes_10M tasks; 64 seeds, 10M steps, k = 2.
#   MODE=probe gradient-cosine probe: ruleheadA1 and ruleheadBZ0.1 with --grad-probe true, 16 seeds x 2M steps, ALL tasks,
#        into runs/navix/probe.  Report: python3 tools/grad_probe_report.py runs/navix/probe
# Env: MODE, GPUS ("0 1 2"), WORKERS_PER_GPU (3), METHODS, N_SEEDS, BUDGET, SEED_CHUNK, MEM_GB, HEADROOM_GB, DRY_RUN, FORCE.
#   smoke test first: SMOKE=1 bash tasks/navix/launch_followup.sh      stop: for f in runs/navix/followup_launch/*.pid; do kill -- -$(cat $f); done
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"; cd "$ROOT"
RUNS_ROOT="${RUNS_ROOT:-$ROOT/runs}"; MODE="${MODE:-grid}"
GPUS="${GPUS:-0 1 2}"; GPUS="${GPUS//,/ }"; WORKERS_PER_GPU="${WORKERS_PER_GPU:-3}"
MAIN_TASKS="LavaCrossingS9N2 Fetch LavaCrossingS9N1 GoToDoor FrozenObstacles DynamicObstaclesRandom DynamicObstacles16Random"
MODES_TASKS="LavaGap DynamicObstacles DistShift"
export RUNS_ROOT K=2 MEM_GB="${MEM_GB:-0}" HEADROOM_GB="${HEADROOM_GB:-4}"

if [[ "${SMOKE:-0}" == 1 ]]; then
  g="${GPUS%% *}"
  for t in LavaCrossingS9N2 Fetch; do
    GPU="$g" TASKS="$t" METHODS="ruleheadB0.1 ruleheadS0.1 ruleheadBZ0.1 ruleheadAC0.3" N_SEEDS=2 SEED_CHUNK=2 BUDGET=200000 \
      RUNS_SUBDIR=navix/followup_smoke FORCE=1 bash tasks/navix/run_casper.sh
    GPU="$g" TASKS="$t" METHODS="ruleheadA1 ruleheadBZ0.1" N_SEEDS=2 SEED_CHUNK=2 BUDGET=200000 TRAIN_ARGS="--grad-probe true" \
      RUNS_SUBDIR=navix/probe_smoke FORCE=1 bash tasks/navix/run_casper.sh
  done
  python3 tools/grad_probe_report.py "$RUNS_ROOT/navix/probe_smoke"
  exit
fi

if [[ "$MODE" == probe ]]; then
  METHODS="${METHODS:-ruleheadA1 ruleheadBZ0.1}"; N_SEEDS="${N_SEEDS:-16}"; BUDGET="${BUDGET:-2000000}"
  JOBS="RUNS_SUBDIR=navix/probe TRAIN_ARGS='--grad-probe true' TASKS='$MAIN_TASKS $MODES_TASKS' bash tasks/navix/run_casper.sh"
else
  METHODS="${METHODS:-ruleheadB0.03 ruleheadB0.1 ruleheadBZ0.1 ruleheadS0.1 ruleheadAC0.3 ruleheadAC1}"
  N_SEEDS="${N_SEEDS:-64}"; BUDGET="${BUDGET:-10000000}"
  JOBS="RUNS_SUBDIR=navix/main TASKS='$MAIN_TASKS' bash tasks/navix/run_casper.sh
      RUNS_SUBDIR=navix/modes_10M TASKS='$MODES_TASKS' bash tasks/navix/run_casper.sh"
fi
export METHODS N_SEEDS BUDGET SEED_CHUNK="${SEED_CHUNK:-$N_SEEDS}"
out="$RUNS_ROOT/navix/followup_launch"; mkdir -p "$out"; stamp="$(date +%Y%m%d_%H%M%S)"
echo "mode $MODE | methods: $METHODS | $N_SEEDS seeds x $BUDGET steps | GPUs $GPUS x $WORKERS_PER_GPU workers"
for g in $GPUS; do
  for w in $(seq 1 "$WORKERS_PER_GPU"); do
    tag="${MODE}_gpu${g}_w$w"; pidfile="$out/$tag.pid"
    if [[ -f "$pidfile" ]] && kill -0 "$(cat "$pidfile")" 2>/dev/null; then echo "worker $tag running; skipping" >&2; continue; fi
    log="$out/worker_${tag}_$stamp.log"
    GPU="$g" setsid nohup bash -c "$JOBS" > "$log" 2>&1 < /dev/null &
    echo $! > "$pidfile"; echo "$tag -> pid $!  log $log"; sleep 20
  done
done
echo "progress: tail -f $out/worker_*_$stamp.log"
