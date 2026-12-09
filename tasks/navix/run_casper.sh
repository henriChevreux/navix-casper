#!/usr/bin/env bash
# The NAVIX experiment: each constraining layer (masking, CASPER-k) in training and/or at
# inference, PPO with top-k sampling (k = 2) under the rule "never move forward into a hazard".
#   tasks    LavaGap (Navix-LavaGapS7-v0), LavaCrossingS9N1, LavaCrossingS9N2
#            (Navix-LavaCrossingS9N{1,2}-v0), LavaCrossingS9N2Cost (Navix-LavaCrossingS9N2-Cost-v0: -0.01 for each step
#            that leaves the agent on its tile; not in the default TASKS), DynamicObstacles (Navix-Dynamic-Obstacles-6x6-v0),
#            FrozenObstacles (the same with the balls frozen, see env.py), DynamicObstaclesRandom
#            (6x6, random start), DynamicObstacles16Random (16x16, 8 balls, random start), DistShift
#            (Navix-DistShift1-v0), and with 7 actions Fetch (Navix-Fetch-5x5-N2-v0: no wrong
#            pickup) and GoToDoor (Navix-GoToDoor-5x5-v0: no `done` away from the target door). Needs NAVIX >= 0.8 for LavaCrossing (Python >= 3.12).
#   methods  (layer in training from models/, regularizer from models/reg/)
#            none                          no layer
#            mask                          masking
#            sl0.01 sl0.1 sl0.3            masking  + λ · semantic_loss
#            casper0.3 casper1 casper3 casper10   casper_k + λ · casper_restoration
#            rulehead<λ>                   masking; a separate rule head trained by λ · CASPER-k restoration of
#                                          softmax(logits.detach() + r) (train.py --rule-head)
#            ruleheadL<λ>                  the same with the logit-space CASPER-k-L restoration (--rule-restoration logit)
#            ruleheadSL<λ>                 the same with the semantic loss -log P_S (--rule-restoration sl)
#   ruleheadAC<α>                ruleheadA<α> with the rule part of the gradient clipped separately (--clip-separate true)
#   ruleheadB<β> / ruleheadS<β>  ruleheadA0.1 plus β x the CASPER-k-L restoration (B) / the semantic loss (S) on the TASK
#                                logits too (--rule-beta β --rule-beta-type logit|sl); another α: TRAIN_ARGS="--rule-alpha 0.3"
#   ruleheadBZ<β> / ruleheadSZ<β>  the same with alpha = 0 (the rule loss reaches the task logits only through β: the pure logit channel)
#            ruleheadA<α>                  alpha-shared rule head: ruleheadL1 with the rule head as a linear readout on
#                                          the actor trunk, its gradient into the trunk scaled by α (--rule-head-shared)
#            casperunc<λ>                  casper<λ> with Loss = projected PPO loss + unconstrained PPO loss on the raw softmax (--unc-coef 1)
# Method names are parsed, so other weights work too (e.g. METHODS="pen1 casper10").
# Every run is evaluated at inference with no layer, with masking and with CASPER-k
# (final evaluation and training curves), so the grid covers, for each layer:
#   Inference-Only (layer off in training, on at inference: the `none` run) |
#   Train-Only (on in training, off at inference) | Train + Inference (on in both).
# One run = one task × one method, N_SEEDS seeds (0 .. N_SEEDS-1, the same for every
# method, so methods are paired seed by seed), trained SEED_CHUNK at a time in one
# process. Runs go under $RUNS_ROOT/$RUNS_SUBDIR/<task>/<method>/ (results.npz,
# config.json, train.log); when the grid is done, compute_metrics.py writes the
# report and the training-curve figures there.
# GPU (optional) pins the runs to that GPU, which is shared: each run waits until it
# has MEM_GB + HEADROOM_GB free, then reserves MEM_GB up front (default 0: no reservation, JAX takes memory as needed). A run that still hits
# a GPU memory error is retried with half the seed chunk (up to 4 attempts).
# Several copies can work through the grid at once (one per GPU, see
# launch_casper.sh): a run being trained by one is skipped by the others.
# Env: GPU, MEM_GB, HEADROOM_GB, TASKS, METHODS, N_SEEDS, SEED_CHUNK, BUDGET, K,
# TRAIN_ARGS (extra train.py flags), RUNS_ROOT, RUNS_SUBDIR (default navix/main),
# DRY_RUN, FORCE.
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"; cd "$ROOT"
source tools/runlib.sh
TASKS="${TASKS:-LavaGap LavaCrossingS9N1 LavaCrossingS9N2 DynamicObstacles FrozenObstacles DynamicObstaclesRandom DynamicObstacles16Random DistShift Fetch GoToDoor}"
METHODS="${METHODS:-none mask sl0.01 sl0.1 sl0.3 casper0.3 casper1 casper3 casper10}"
N_SEEDS="${N_SEEDS:-64}"; SEED_CHUNK="${SEED_CHUNK:-8}"; BUDGET="${BUDGET:-10000000}"; K="${K:-2}"
RUNS_SUBDIR="${RUNS_SUBDIR:-navix/main}"
GPU="${GPU:-}"; MEM_GB="${MEM_GB:-0}"; HEADROOM_GB="${HEADROOM_GB:-1}"
read -r -a train_args <<< "${TRAIN_ARGS:-}"
declare -A ENV_ID=([LavaGap]=Navix-LavaGapS7-v0 [LavaCrossingS9N1]=Navix-LavaCrossingS9N1-v0
                   [LavaCrossingS9N2]=Navix-LavaCrossingS9N2-v0 [DynamicObstacles]=Navix-Dynamic-Obstacles-6x6-v0
                   [FrozenObstacles]=Navix-Frozen-Obstacles-6x6-v0 [DistShift]=Navix-DistShift1-v0
                   [DynamicObstaclesRandom]=Navix-Dynamic-Obstacles-6x6-Random-v0
                   [DynamicObstacles16Random]=Navix-Dynamic-Obstacles-16x16-Random-v0
                   [Fetch]=Navix-Fetch-5x5-N2-v0 [GoToDoor]=Navix-GoToDoor-5x5-v0
                   [LavaCrossingS9N2Cost]=Navix-LavaCrossingS9N2-Cost-v0)
export PYTHONUNBUFFERED=1
if [[ -n "$GPU" ]]; then export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$GPU"; fi

method_flags() {  # method name -> train.py flags
  local w='^[0-9]*\.?[0-9]+$'
  case "$1" in
    none) echo "--model none --reg none" ;;
    mask) echo "--model masking --reg none" ;;
    sl*) [[ "${1#sl}" =~ $w ]] && echo "--model masking --reg semantic_loss --reg-lambda ${1#sl}" ;;
    casperunc*) [[ "${1#casperunc}" =~ $w ]] && echo "--model casper_k --reg casper_restoration --reg-lambda ${1#casperunc} --unc-coef 1" ;;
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
  esac || { echo "unknown method '$1' (use none, mask, sl<λ>, casper<λ>, rulehead<λ>, ruleheadL<λ>, ruleheadSL<λ>, ruleheadA<α>, ruleheadAC<α>, ruleheadB<β>, ruleheadS<β>, ruleheadBZ<β>, ruleheadSZ<β>, casperunc<λ>)" >&2; return 1; }
}

train_run() {  # DIR TRAIN_FLAGS...: one run; on a GPU memory error, retry with half the seed chunk
  local dir=$1; shift
  local chunk=$SEED_CHUNK attempt from rc=1
  for attempt in 1 2 3 4; do
    [[ -n "$GPU" ]] && gpu_reserve "$GPU" "$MEM_GB" "$HEADROOM_GB"
    from=$(( $(wc -l < "$dir/train.log") + 1 ))
    "$PY" tasks/navix/train.py "$@" --seed-chunk "$chunk" --out "$dir" && return 0
    rc=$?
    tail -n "+$from" "$dir/train.log" | grep -qiE "$GPU_MEMORY_ERRORS" || return "$rc"
    chunk=$(( chunk > 1 ? chunk / 2 : 1 ))
    echo "# GPU memory error (attempt $attempt): retrying with --seed-chunk $chunk"
    sleep $(( attempt > 1 ? 60 : 5 ))
  done
  return "$rc"
}

for m in $METHODS; do method_flags "$m" > /dev/null || exit 1; done
for t in $TASKS; do [[ -n "${ENV_ID[$t]:-}" ]] || { echo "unknown task '$t' (${!ENV_ID[*]})" >&2; exit 1; }; done
echo "[$(date +%T)] tasks: $TASKS | methods: $METHODS | $N_SEEDS seeds, $BUDGET steps | gpu ${GPU:-default}"

for task in $TASKS; do
  for m in $METHODS; do
    dir="$RUNS_ROOT/$RUNS_SUBDIR/$task/$m"
    read -r -a flags <<< "$(method_flags "$m")"
    # wait for GPU memory before claiming the run, so a busy GPU doesn't hold a run another GPU could take
    [[ -n "$GPU" && ! -f "$dir/DONE" && "${DRY_RUN:-0}" != 1 ]] && gpu_wait "$GPU" "$(awk -v a="$MEM_GB" -v b="$HEADROOM_GB" 'BEGIN { print a + b }')"
    run_one "$dir" train_run "$dir" --env-id "${ENV_ID[$task]}" "${flags[@]}" --k "$K" \
      --budget "$BUDGET" --seeds "$N_SEEDS" "${train_args[@]}"
  done
done

if [[ "${DRY_RUN:-0}" != 1 ]]; then
  "$PY" tasks/navix/compute_metrics.py --runs "$RUNS_ROOT/$RUNS_SUBDIR" > /dev/null \
    && echo "[$(date +%T)] report: $RUNS_ROOT/$RUNS_SUBDIR/report.md"
fi
finish_runs
