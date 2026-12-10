#!/usr/bin/env bash
# Gradient-cosine probe on MinAtar Seaquest-18 and Asterix (models/rule_grads.py, tools/grad_probe_report.py), detached:
# ruleheadA1 with --grad-probe true, 16 seeds x 2M steps, into runs/pgx/{seaquest,asterix}/probe.
# Report: python3 tools/grad_probe_report.py runs/pgx/seaquest/probe runs/pgx/asterix/probe
# One worker per GPU, shared queue; relaunching resumes. Env: GPUS ("0 1 2"), METHODS, MEM_GB, HEADROOM_GB, DRY_RUN, FORCE.
#   smoke test first: SMOKE=1 bash tasks/pgx/launch_followup.sh        stop: for f in runs/pgx/followup_launch/*.pid; do kill -- -$(cat $f); done
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"; cd "$ROOT"
RUNS_ROOT="${RUNS_ROOT:-$ROOT/runs}"
GPUS="${GPUS:-0 1 2}"; GPUS="${GPUS//,/ }"
export RUNS_ROOT MEM_GB="${MEM_GB:-0}" HEADROOM_GB="${HEADROOM_GB:-4}"

if [[ "${SMOKE:-0}" == 1 ]]; then
  g="${GPUS%% *}"
  env GPU="$g" ACTIONS=18 RULE=surface K=4 BUDGET=100000 N_SEEDS=2 SEED_CHUNK=2 METHODS="ruleheadA1" TRAIN_ARGS="--grad-probe true" \
    RUNS_SUBDIR=pgx/followup_smoke/seaquest_probe FORCE=1 bash tasks/pgx/seaquest/run_casper.sh
  env GPU="$g" K=3 BUDGET=100000 N_SEEDS=2 SEED_CHUNK=2 METHODS="ruleheadA1" TRAIN_ARGS="--grad-probe true" \
    RUNS_SUBDIR=pgx/followup_smoke/asterix_probe FORCE=1 bash tasks/pgx/asterix/run_casper.sh
  python3 tools/grad_probe_report.py "$RUNS_ROOT/pgx/followup_smoke/seaquest_probe" "$RUNS_ROOT/pgx/followup_smoke/asterix_probe"
  exit
fi

M="${METHODS:-ruleheadA1}"
SQ="METHODS='$M' TRAIN_ARGS='--grad-probe true' SEED_CHUNK=16 ACTIONS=18 RULE=surface K=4 BUDGET=2000000 N_SEEDS=16 RUNS_SUBDIR=pgx/seaquest/probe"
AX="METHODS='$M' TRAIN_ARGS='--grad-probe true' SEED_CHUNK=16 K=3 BUDGET=2000000 N_SEEDS=16 RUNS_SUBDIR=pgx/asterix/probe"
out="$RUNS_ROOT/pgx/followup_launch"; mkdir -p "$out"; stamp="$(date +%Y%m%d_%H%M%S)"
echo "probe | methods: $M | GPUs $GPUS, 1 worker each"
for g in $GPUS; do
  pidfile="$out/probe_gpu$g.pid"
  if [[ -f "$pidfile" ]] && kill -0 "$(cat "$pidfile")" 2>/dev/null; then echo "GPU $g worker running; skipping" >&2; continue; fi
  log="$out/worker_probe_gpu${g}_$stamp.log"
  GPU="$g" setsid nohup bash -c "
    env $SQ bash tasks/pgx/seaquest/run_casper.sh
    env $AX bash tasks/pgx/asterix/run_casper.sh" > "$log" 2>&1 < /dev/null &
  echo $! > "$pidfile"; echo "gpu $g -> pid $!  log $log"; sleep 20
done
echo "progress: tail -f $out/worker_*_$stamp.log"
