#!/usr/bin/env bash
# Follow-ups to the alpha-shared rule head on MinAtar Seaquest-18 and Asterix, detached.
#   MODE=grid (default) into the grids holding the baselines (protocols of launch_alpha.sh):
#        ruleheadBZ<β>/ruleheadSZ<β>  alpha 0 + β x CASPER-k-L restoration / SL on the task logits; ruleheadAC<α> clipped per head
#        default BZ0.1 BZ0.3 SZ0.1 SZ0.3 AC0.3 AC1 (Seaquest 64 seeds 20M; Asterix 128 seeds 10M)
#   MODE=probe gradient-cosine probe: ruleheadA1 and ruleheadBZ0.1, --grad-probe true, 16 seeds x 2M steps, into
#        runs/pgx/{seaquest,asterix}/probe.  Report: python3 tools/grad_probe_report.py runs/pgx/seaquest/probe runs/pgx/asterix/probe
# One worker per GPU, shared queue; relaunching resumes. Env: MODE, GPUS, METHODS, MEM_GB, HEADROOM_GB, DRY_RUN, FORCE.
#   smoke test first: SMOKE=1 bash tasks/pgx/launch_followup.sh        stop: for f in runs/pgx/followup_launch/*.pid; do kill -- -$(cat $f); done
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"; cd "$ROOT"
RUNS_ROOT="${RUNS_ROOT:-$ROOT/runs}"; MODE="${MODE:-grid}"
GPUS="${GPUS:-0 1 2}"; GPUS="${GPUS//,/ }"
export RUNS_ROOT MEM_GB="${MEM_GB:-0}" HEADROOM_GB="${HEADROOM_GB:-4}"

if [[ "${SMOKE:-0}" == 1 ]]; then
  g="${GPUS%% *}"; S="ACTIONS=18 RULE=surface K=4"; A="K=3"
  env GPU="$g" $S BUDGET=100000 N_SEEDS=2 SEED_CHUNK=2 METHODS="ruleheadBZ0.1 ruleheadSZ0.1 ruleheadAC0.3" RUNS_SUBDIR=pgx/followup_smoke/seaquest FORCE=1 bash tasks/pgx/seaquest/run_casper.sh
  env GPU="$g" $S BUDGET=100000 N_SEEDS=2 SEED_CHUNK=2 METHODS="ruleheadA1 ruleheadBZ0.1" TRAIN_ARGS="--grad-probe true" RUNS_SUBDIR=pgx/followup_smoke/seaquest_probe FORCE=1 bash tasks/pgx/seaquest/run_casper.sh
  env GPU="$g" $A BUDGET=100000 N_SEEDS=2 SEED_CHUNK=2 METHODS="ruleheadBZ0.1 ruleheadSZ0.1 ruleheadAC0.3" RUNS_SUBDIR=pgx/followup_smoke/asterix FORCE=1 bash tasks/pgx/asterix/run_casper.sh
  env GPU="$g" $A BUDGET=100000 N_SEEDS=2 SEED_CHUNK=2 METHODS="ruleheadA1 ruleheadBZ0.1" TRAIN_ARGS="--grad-probe true" RUNS_SUBDIR=pgx/followup_smoke/asterix_probe FORCE=1 bash tasks/pgx/asterix/run_casper.sh
  python3 tools/grad_probe_report.py "$RUNS_ROOT/pgx/followup_smoke/seaquest_probe" "$RUNS_ROOT/pgx/followup_smoke/asterix_probe"
  exit
fi

if [[ "$MODE" == probe ]]; then
  M="${METHODS:-ruleheadA1 ruleheadBZ0.1}"
  SQ="METHODS='$M' TRAIN_ARGS='--grad-probe true' SEED_CHUNK=16 ACTIONS=18 RULE=surface K=4 BUDGET=2000000 N_SEEDS=16 RUNS_SUBDIR=pgx/seaquest/probe"
  AX="METHODS='$M' TRAIN_ARGS='--grad-probe true' SEED_CHUNK=16 K=3 BUDGET=2000000 N_SEEDS=16 RUNS_SUBDIR=pgx/asterix/probe"
else
  M="${METHODS:-ruleheadBZ0.1 ruleheadBZ0.3 ruleheadSZ0.1 ruleheadSZ0.3 ruleheadAC0.3 ruleheadAC1}"
  SQ="METHODS='$M' SEED_CHUNK=64 ACTIONS=18 RULE=surface K=4 BUDGET=20000000 N_SEEDS=64 RUNS_SUBDIR=pgx/seaquest/a18_surface_k4_20M"
  AX="METHODS='$M' SEED_CHUNK=64 K=3 BUDGET=10000000 N_SEEDS=128 RUNS_SUBDIR=pgx/asterix/logit_k3"
fi
out="$RUNS_ROOT/pgx/followup_launch"; mkdir -p "$out"; stamp="$(date +%Y%m%d_%H%M%S)"
echo "mode $MODE | methods: $M | GPUs $GPUS, 1 worker each"
for g in $GPUS; do
  pidfile="$out/${MODE}_gpu$g.pid"
  if [[ -f "$pidfile" ]] && kill -0 "$(cat "$pidfile")" 2>/dev/null; then echo "GPU $g worker running; skipping" >&2; continue; fi
  log="$out/worker_${MODE}_gpu${g}_$stamp.log"
  GPU="$g" setsid nohup bash -c "
    env $SQ bash tasks/pgx/seaquest/run_casper.sh
    env $AX bash tasks/pgx/asterix/run_casper.sh" > "$log" 2>&1 < /dev/null &
  echo $! > "$pidfile"; echo "gpu $g -> pid $!  log $log"; sleep 20
done
echo "progress: tail -f $out/worker_*_$stamp.log"
