#!/usr/bin/env bash
# The MinAtar Asterix experiment (Pgx, GPU): each constraining layer (masking, CASPER-k) in training
# and/or at inference, PPO with top-k sampling (k = 3 by default, K) under the rule "never move into a
# collision" (env.py).
#   methods  (layer in training from models/, regularizer from models/reg/)
#            none                                 no layer
#            mask                                 masking
#            sl0.01 sl0.1 sl0.3 sl1               masking  + λ · semantic_loss
#            casper1 casper3                      casper_k + λ · casper_restoration
#            casperL0.03 casperL0.1 casperL0.3 casperL1 casperL3   casper_k_l + λ · casper_l_restoration (logit
#                                                 space; executes as masking, --casper-delta 2 by default)
#   λr ≥ 10 for casper is no longer in the grid (it collapses to a flat policy on Asterix); casper10 etc.
#   still work as method names.
#   tested once, kept for reference, not used in further experiments (train.py, --casper-gate / --casper-gamma):
#            caspergate<λ>    casper_k + λ · casper_restoration on rule-active steps only (gate: loss)
#            casperskip<λ>    casper_k and restoration on rule-active steps only, plain top-k on the
#                             others (gate: layer)
#            caspertilt<λ>      casper_k with gamma-tilted margins, gamma = 1 (--casper-gamma 1)
#            caspertiltskip<λ>  the same with the gate: layer
#            e.g. METHODS="caspergate1 caspergate10 caspergate100 casperskip1 casperskip10 casperskip100"
#   rulehead<λ> / ruleheadL<λ>   masking; a separate rule head trained by λ · CASPER-k restoration (prob
#                                space) / CASPER-k-L restoration (logit space) of logits.detach() + r (train.py --rule-head)
#   ruleheadSL<λ>                the same with the semantic loss -log P_S of softmax(logits.detach() + r)
#   ruleheadAC<α>                ruleheadA<α> with the rule part of the gradient clipped separately (--clip-separate true)
#   ruleheadB<β> / ruleheadS<β>  ruleheadA0.1 plus β x the CASPER-k-L restoration (B) / the semantic loss (S) on the TASK
#                                logits too (--rule-beta β --rule-beta-type logit|sl); another α: TRAIN_ARGS="--rule-alpha 0.3"
#   ruleheadBZ<β> / ruleheadSZ<β>  the same with alpha = 0 (the rule loss reaches the task logits only through β: the pure logit channel)
#   ruleheadA<α>                 alpha-shared rule head: ruleheadL1 with the rule head as a linear readout on the actor
#                                trunk, its gradient into the trunk scaled by α (--rule-head-shared --rule-alpha α)
# Method names are parsed, so other weights work too (e.g. METHODS="sl3 casper300").
# Every run is evaluated at inference with no layer, with masking and with CASPER-k (final
# evaluation and training curves): Inference-Only (the `none` run) | Train-Only | Train + Inference.
# One run = one method, N_SEEDS seeds (0 .. N_SEEDS-1, the same for every method, so methods are
# paired seed by seed), trained SEED_CHUNK at a time in one process, under
# $RUNS_ROOT/$RUNS_SUBDIR/<method>/ (results.npz, config.json, train.log). When the grid is done,
# compute_metrics.py writes the report and the training-curve figure there.
# GPU (optional) pins the runs to that GPU, which is shared: each run waits until it has
# MEM_GB + HEADROOM_GB free, then reserves MEM_GB up front (default 0: no reservation, JAX takes memory as needed). A run that still hits a GPU memory
# error is retried with half the seed chunk (up to 4 attempts). Several copies can work through
# the grid at once (one per GPU, see launch_casper.sh; more than one per GPU slows every run down):
# a run being trained by one is skipped by the others; finished runs (DONE) are skipped, so
# relaunching resumes. Progress: bash tools/progress.sh $RUNS_ROOT/$RUNS_SUBDIR
# Env: GPU, MEM_GB, HEADROOM_GB, METHODS, N_SEEDS, SEED_CHUNK, BUDGET, K, TRAIN_ARGS (extra train.py
# flags), RUNS_ROOT, RUNS_SUBDIR (default pgx/asterix/k<K>), DRY_RUN, FORCE.
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"; cd "$ROOT"
source tools/runlib.sh
METHODS="${METHODS:-none mask sl0.01 sl0.1 sl0.3 sl1 casper1 casper3 casperL0.03 casperL0.1 casperL0.3 casperL1 casperL3}"
N_SEEDS="${N_SEEDS:-64}"; SEED_CHUNK="${SEED_CHUNK:-64}"; BUDGET="${BUDGET:-10000000}"; K="${K:-3}"
RUNS_SUBDIR="${RUNS_SUBDIR:-pgx/asterix/k$K}"
GPU="${GPU:-}"; MEM_GB="${MEM_GB:-0}"; HEADROOM_GB="${HEADROOM_GB:-1}"
read -r -a train_args <<< "${TRAIN_ARGS:-}"
export PYTHONUNBUFFERED=1
if [[ -n "$GPU" ]]; then export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$GPU"; fi

method_flags() {  # method name -> train.py flags
  local w='^[0-9]*\.?[0-9]+$'
  case "$1" in
    none) echo "--model none --reg none" ;;
    mask) echo "--model masking --reg none" ;;
    sl*) [[ "${1#sl}" =~ $w ]] && echo "--model masking --reg semantic_loss --reg-lambda ${1#sl}" ;;
    casperL*) [[ "${1#casperL}" =~ $w ]] && echo "--model casper_k_l --reg casper_l_restoration --reg-lambda ${1#casperL}" ;;
    caspertiltskip*) [[ "${1#caspertiltskip}" =~ $w ]] && echo "--model casper_k --reg casper_restoration --reg-lambda ${1#caspertiltskip} --casper-gamma 1 --casper-gate layer" ;;
    caspertilt*) [[ "${1#caspertilt}" =~ $w ]] && echo "--model casper_k --reg casper_restoration --reg-lambda ${1#caspertilt} --casper-gamma 1" ;;
    caspergate*) [[ "${1#caspergate}" =~ $w ]] && echo "--model casper_k --reg casper_restoration --reg-lambda ${1#caspergate} --casper-gate loss" ;;
    casperskip*) [[ "${1#casperskip}" =~ $w ]] && echo "--model casper_k --reg casper_restoration --reg-lambda ${1#casperskip} --casper-gate layer" ;;
    casper*) [[ "${1#casper}" =~ $w ]] && echo "--model casper_k --reg casper_restoration --reg-lambda ${1#casper}" ;;
    ruleheadBZ*) [[ "${1#ruleheadBZ}" =~ $w ]] && echo "--model masking --reg casper_restoration --reg-lambda 1 --rule-head true --rule-restoration logit --rule-head-shared true --rule-alpha 0 --rule-beta ${1#ruleheadBZ} --rule-beta-type logit" ;;
    ruleheadSZ*) [[ "${1#ruleheadSZ}" =~ $w ]] && echo "--model masking --reg casper_restoration --reg-lambda 1 --rule-head true --rule-restoration logit --rule-head-shared true --rule-alpha 0 --rule-beta ${1#ruleheadSZ} --rule-beta-type sl" ;;
    ruleheadAC*) [[ "${1#ruleheadAC}" =~ $w ]] && echo "--model masking --reg casper_restoration --reg-lambda 1 --rule-head true --rule-restoration logit --rule-head-shared true --rule-alpha ${1#ruleheadAC} --clip-separate true" ;;
    ruleheadA*) [[ "${1#ruleheadA}" =~ $w ]] && echo "--model masking --reg casper_restoration --reg-lambda 1 --rule-head true --rule-restoration logit --rule-head-shared true --rule-alpha ${1#ruleheadA}" ;;
    ruleheadSL*) [[ "${1#ruleheadSL}" =~ $w ]] && echo "--model masking --reg semantic_loss --reg-lambda ${1#ruleheadSL} --rule-head true --rule-restoration sl" ;;
    ruleheadB*) [[ "${1#ruleheadB}" =~ $w ]] && echo "--model masking --reg casper_restoration --reg-lambda 1 --rule-head true --rule-restoration logit --rule-head-shared true --rule-alpha 0.1 --rule-beta ${1#ruleheadB} --rule-beta-type logit" ;;
    ruleheadS*) [[ "${1#ruleheadS}" =~ $w ]] && echo "--model masking --reg casper_restoration --reg-lambda 1 --rule-head true --rule-restoration logit --rule-head-shared true --rule-alpha 0.1 --rule-beta ${1#ruleheadS} --rule-beta-type sl" ;;
    ruleheadL*) [[ "${1#ruleheadL}" =~ $w ]] && echo "--model masking --reg casper_restoration --reg-lambda ${1#ruleheadL} --rule-head true --rule-restoration logit" ;;
    rulehead*) [[ "${1#rulehead}" =~ $w ]] && echo "--model masking --reg casper_restoration --reg-lambda ${1#rulehead} --rule-head true" ;;
    *) false ;;
  esac || { echo "unknown method '$1' (use none, mask, sl<λ>, casper<λ>, rulehead<λ>, ruleheadL<λ>, ruleheadSL<λ>, ruleheadA<α>, ruleheadAC<α>, ruleheadB<β>, ruleheadS<β>, ruleheadBZ<β>, ruleheadSZ<β>, casperL<λ>, caspergate<λ>, casperskip<λ>, caspertilt<λ>, caspertiltskip<λ>)" >&2; return 1; }
}

train_run() {  # DIR TRAIN_FLAGS...: one run; on a GPU memory error, retry with half the seed chunk
  local dir=$1; shift
  local chunk=$SEED_CHUNK attempt from rc=1
  for attempt in 1 2 3 4; do
    [[ -n "$GPU" ]] && gpu_reserve "$GPU" "$MEM_GB" "$HEADROOM_GB"
    from=$(( $(wc -l < "$dir/train.log") + 1 ))
    "$PY" tasks/pgx/asterix/train.py "$@" --seed-chunk "$chunk" --out "$dir" && return 0
    rc=$?
    tail -n "+$from" "$dir/train.log" | grep -qiE "$GPU_MEMORY_ERRORS" || return "$rc"
    chunk=$(( chunk > 1 ? chunk / 2 : 1 ))
    echo "# GPU memory error (attempt $attempt): retrying with --seed-chunk $chunk"
    sleep $(( attempt > 1 ? 60 : 5 ))
  done
  return "$rc"
}

for m in $METHODS; do method_flags "$m" > /dev/null || exit 1; done
echo "[$(date +%T)] minatar asterix (pgx) | k $K | methods: $METHODS | $N_SEEDS seeds, $BUDGET steps | gpu ${GPU:-default}"

for m in $METHODS; do
  dir="$RUNS_ROOT/$RUNS_SUBDIR/$m"
  read -r -a flags <<< "$(method_flags "$m")"
  # wait for GPU memory before claiming the run, so a busy GPU doesn't hold a run another GPU could take
  [[ -n "$GPU" && ! -f "$dir/DONE" && "${DRY_RUN:-0}" != 1 ]] && gpu_wait "$GPU" "$(awk -v a="$MEM_GB" -v b="$HEADROOM_GB" 'BEGIN { print a + b }')"
  run_one "$dir" train_run "$dir" "${flags[@]}" --k "$K" --budget "$BUDGET" --seeds "$N_SEEDS" "${train_args[@]}"
done

if [[ "${DRY_RUN:-0}" != 1 ]]; then
  "$PY" tasks/pgx/asterix/compute_metrics.py --runs "$RUNS_ROOT/$RUNS_SUBDIR" > /dev/null \
    && echo "[$(date +%T)] report: $RUNS_ROOT/$RUNS_SUBDIR/report.md"
fi
finish_runs
