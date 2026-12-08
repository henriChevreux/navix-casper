#!/usr/bin/env bash
# The alpha-shared rule head (ruleheadA<α>, docs: casper_k/alpha_sharing.tex) on MinAtar Seaquest-18 and Asterix,
# detached. The runs go into the grids that hold the ruleheadL1 / SL / CASPER-k baselines, with their protocol:
#   Seaquest  runs/pgx/seaquest/a18_surface_k4_20M   18 actions, rule surface, k = 4, 20M steps, 64 seeds
#   Asterix   runs/pgx/asterix/logit_k3              rule no_collision,        k = 3, 10M steps, 128 seeds
# Parallelism: ONE worker per GPU (default GPUs 0 1 2), sharing one queue through the per-run locks; finished runs are
# skipped, so relaunching resumes. Unlike NAVIX, Pgx runs saturate a GPU (the game itself runs on it): the Seaquest
# grid with 2 workers per GPU took 81 min per run vs 25 min for a run alone. Every worker takes the Seaquest runs
# first (longest first), then Asterix: 8 runs, about 50 min on 3 GPUs (estimate from past run times).
# Env: GPUS, ALPHAS (default "0 0.1 0.3 1"), MEM_GB, HEADROOM_GB, DRY_RUN, FORCE, RUNS_ROOT.
#   smoke test first:  SMOKE=1 bash tasks/pgx/launch_alpha.sh   (foreground, first GPU, 2 seeds, 100k steps)
#   progress:          tail -f runs/pgx/alpha_launch/worker_*.log
#   stop:              for f in runs/pgx/alpha_launch/*.pid; do kill -- -$(cat $f); done
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"; cd "$ROOT"
RUNS_ROOT="${RUNS_ROOT:-$ROOT/runs}"
GPUS="${GPUS:-0 1 2}"; GPUS="${GPUS//,/ }"
ALPHAS="${ALPHAS:-0 0.1 0.3 1}"
METHODS=""; for a in $ALPHAS; do METHODS+="ruleheadA$a "; done; METHODS="${METHODS% }"
export RUNS_ROOT METHODS MEM_GB="${MEM_GB:-0}" HEADROOM_GB="${HEADROOM_GB:-4}" SEED_CHUNK=64
SQ="ACTIONS=18 RULE=surface K=4 BUDGET=20000000 N_SEEDS=64 RUNS_SUBDIR=pgx/seaquest/a18_surface_k4_20M"
AX="K=3 BUDGET=10000000 N_SEEDS=128 RUNS_SUBDIR=pgx/asterix/logit_k3"

if [[ "${SMOKE:-0}" == 1 ]]; then
  g="${GPUS%% *}"
  env GPU="$g" ACTIONS=18 RULE=surface K=4 BUDGET=100000 N_SEEDS=2 SEED_CHUNK=2 RUNS_SUBDIR=pgx/alpha_smoke/seaquest FORCE=1 \
    bash tasks/pgx/seaquest/run_casper.sh
  env GPU="$g" K=3 BUDGET=100000 N_SEEDS=2 SEED_CHUNK=2 RUNS_SUBDIR=pgx/alpha_smoke/asterix FORCE=1 \
    bash tasks/pgx/asterix/run_casper.sh
  exit
fi

out="$RUNS_ROOT/pgx/alpha_launch"; mkdir -p "$out"
stamp="$(date +%Y%m%d_%H%M%S)"
echo "methods: $METHODS | Seaquest (64 seeds, 20M) then Asterix (128 seeds, 10M) | GPUs $GPUS, 1 worker each"
for g in $GPUS; do
  pidfile="$out/gpu$g.pid"
  if [[ -f "$pidfile" ]] && kill -0 "$(cat "$pidfile")" 2>/dev/null; then
    echo "worker on GPU $g already running (pid $(cat "$pidfile")); skipping" >&2; continue
  fi
  log="$out/worker_gpu${g}_$stamp.log"
  GPU="$g" setsid nohup bash -c "
    env $SQ bash tasks/pgx/seaquest/run_casper.sh
    env $AX bash tasks/pgx/asterix/run_casper.sh" > "$log" 2>&1 < /dev/null &
  echo $! > "$pidfile"
  echo "gpu $g -> pid $!  log $log"
  sleep 20  # stagger: each worker claims a different run
done
echo "progress: tail -f $out/worker_*_$stamp.log"
echo "stop:     for f in $out/*.pid; do kill -- -\$(cat \$f); done"
