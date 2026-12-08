#!/usr/bin/env bash
# The alpha-shared rule head (ruleheadA<α>, docs: casper_k/alpha_sharing.tex) on every NAVIX task, detached.
# The runs go into the existing grids, next to the baselines (mask, casper<λ>, ruleheadL1, ...), so each grid's
# report.md compares them directly:
#   navix/main        LavaCrossingS9N1 LavaCrossingS9N2 FrozenObstacles DynamicObstaclesRandom
#                     DynamicObstacles16Random Fetch GoToDoor
#   navix/modes_10M   LavaGap DynamicObstacles DistShift
# Same protocol as those grids: 64 seeds (0..63, paired with the baselines), 10M steps, k = 2.
# Parallelism: WORKERS_PER_GPU workers on each GPU in GPUS share one queue (each run is locked by the worker training
# it; finished runs are skipped, so relaunching resumes). Each worker does the main grid, then modes_10M. Runs are
# independent jitted programs, so sharing a GPU changes throughput only, never a run's results.
# Env: GPUS (default "0 1 2"), WORKERS_PER_GPU (default 3), ALPHAS (default "0 0.1 0.3 1"), SEED_CHUNK (default 64:
# all seeds in one vmap, ~2x faster than 8; halved automatically on a GPU memory error), MEM_GB, HEADROOM_GB,
# DRY_RUN, FORCE, RUNS_ROOT.
#   smoke test first:  SMOKE=1 bash tasks/navix/launch_alpha.sh   (foreground, GPU 0, 2 seeds, 200k steps, ~2 min)
#   progress:          tail -f runs/navix/alpha_launch/worker_*.log
#   stop:              for f in runs/navix/alpha_launch/*.pid; do kill -- -$(cat $f); done
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"; cd "$ROOT"
RUNS_ROOT="${RUNS_ROOT:-$ROOT/runs}"
GPUS="${GPUS:-0 1 2}"; GPUS="${GPUS//,/ }"
WORKERS_PER_GPU="${WORKERS_PER_GPU:-3}"
ALPHAS="${ALPHAS:-0 0.1 0.3 1}"
METHODS=""; for a in $ALPHAS; do METHODS+="ruleheadA$a "; done; METHODS="${METHODS% }"
MAIN_TASKS="LavaCrossingS9N2 Fetch LavaCrossingS9N1 GoToDoor FrozenObstacles DynamicObstaclesRandom DynamicObstacles16Random"
MODES_TASKS="LavaGap DynamicObstacles DistShift"
export RUNS_ROOT METHODS N_SEEDS="${N_SEEDS:-64}" SEED_CHUNK="${SEED_CHUNK:-64}" BUDGET="${BUDGET:-10000000}" K=2 \
       MEM_GB="${MEM_GB:-0}" HEADROOM_GB="${HEADROOM_GB:-4}"

if [[ "${SMOKE:-0}" == 1 ]]; then  # every alpha on the two key tasks, tiny budget, into a scratch grid
  for t in LavaCrossingS9N2 Fetch; do
    GPU="${GPUS%% *}" TASKS="$t" N_SEEDS=2 SEED_CHUNK=2 BUDGET=200000 RUNS_SUBDIR=navix/alpha_smoke FORCE=1 \
      bash tasks/navix/run_casper.sh
  done
  exit
fi

out="$RUNS_ROOT/navix/alpha_launch"; mkdir -p "$out"
stamp="$(date +%Y%m%d_%H%M%S)"
echo "methods: $METHODS | $N_SEEDS seeds x $BUDGET steps | GPUs $GPUS x $WORKERS_PER_GPU workers"
for g in $GPUS; do
  for w in $(seq 1 "$WORKERS_PER_GPU"); do
    tag="gpu${g}_w$w"; pidfile="$out/$tag.pid"
    if [[ -f "$pidfile" ]] && kill -0 "$(cat "$pidfile")" 2>/dev/null; then
      echo "worker $tag already running (pid $(cat "$pidfile")); skipping" >&2; continue
    fi
    log="$out/worker_${tag}_$stamp.log"
    GPU="$g" setsid nohup bash -c "
      RUNS_SUBDIR=navix/main TASKS='$MAIN_TASKS' bash tasks/navix/run_casper.sh
      RUNS_SUBDIR=navix/modes_10M TASKS='$MODES_TASKS' bash tasks/navix/run_casper.sh" > "$log" 2>&1 < /dev/null &
    echo $! > "$pidfile"
    echo "$tag -> pid $!  log $log"
    sleep 20  # stagger: each worker claims a different run and compiles while the others start
  done
done
echo "progress: tail -f $out/worker_*_$stamp.log"
echo "stop:     for f in $out/*.pid; do kill -- -\$(cat \$f); done"
