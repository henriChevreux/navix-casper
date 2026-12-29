#!/usr/bin/env bash
# Top-k list compliance (list_compliance/README.md): runs grids in the foreground on one GPU. Each run = one method of one grid, all
# its seeds; it goes to $RUNS_ROOT/lists/<grid>/<method>/ (seed<i>.json, config.json, train.log). Finished runs are marked DONE and
# skipped; finished seeds inside a run are skipped too, so relaunching resumes. Several workers (launch.sh) share the queue via locks.
#   GRIDS    in order of priority (default below: the main claim first, then the slates, then the mechanism and robustness checks)
#   METHODS  replaces the methods of every grid in GRIDS, e.g. METHODS="sl3000 casperL10" GRIDS=lm_groups
#   MODEL    the language model (default HuggingFaceTB/SmolLM2-360M); the grid folder is named after it
#   SMOKE=1  tiny versions of slate_k20 and lm_groups (135M model), into $RUNS_ROOT/lists_smoke
# Env: GPU, PY (default .venv-lists/bin/python), RUNS_ROOT, HEADROOM_GB (free GPU memory to wait for, default 12), DRY_RUN, FORCE.
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"; cd "$ROOT"
[[ -z "${PY:-}" && -x "$ROOT/.venv-lists/bin/python" ]] && PY="$ROOT/.venv-lists/bin/python"
source tools/runlib.sh
GPU="${GPU:-}"; HEADROOM_GB="${HEADROOM_GB:-12}"
MODEL="${MODEL:-HuggingFaceTB/SmolLM2-360M}"; MTAG="${MODEL##*/}"
export PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TOKENIZERS_PARALLELISM=false
[[ -n "$GPU" ]] && export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$GPU"
GRIDS="${GRIDS:-lm_groups slate_k20 slate_k50 lm_topics lm_groups_k5 lm_groups_k20 lm_qwen slate_k5 lm_groups_ce}"
LISTS="lists"

w() { local f=$1; shift; local o=""; for x in "$@"; do o+="$f$x "; done; echo "$o"; }   # w sl 1 3 -> "sl1 sl3"
# weights: the most informative families first; each list spans the range found on CPU pilots plus margins both ways
SLATE_M="none $(w casperL 0.01 0.03 0.1 0.3 1 3) $(w sl 1 3 10 30 100 300) $(w slk 3 10 30 100 300 1000) $(w hinge 0.01 0.03 0.1 0.3 1 3) $(w slt 1 3 10 30 100 300) $(w casper 100 1000 10000 100000 1000000)"
LM_M="none $(w casperL 0.003 0.01 0.03 0.1 0.3 1 3) $(w sl 1 3 10 30 100 300 1000) $(w slk 3 10 30 100 300 1000 3000) $(w hinge 0.003 0.01 0.03 0.1 0.3 1 3) $(w slt 10 100 1000 10000)"
LM_K="$(w casperL 0.003 0.01 0.03 0.1 0.3 1 3) $(w slk 3 10 30 100 300 1000 3000) $(w hinge 0.01 0.1 1)"   # k-dependent losses only
LM_SMALL="none $(w casperL 0.01 0.03 0.1 0.3 1 3) $(w sl 3 10 30 100 300 1000) $(w slk 10 30 100 300 1000)"

grid() {  # name -> SUB SCRIPT ARGS M
  case "$1" in
    slate_k*)  SUB="slate_ml-1m_k${1#slate_k}"; SCRIPT=list_compliance/slate.py; M="$SLATE_M"
               ARGS="--data ${DATA:-ml-1m} --k ${1#slate_k} --seeds 8 --steps 6000" ;;
    lm_groups) SUB="lm_groups_${MTAG}_k40"; SCRIPT=list_compliance/lm.py; M="$LM_M"
               ARGS="--model $MODEL --rule groups --k 40 --seeds 6" ;;
    lm_topics) SUB="lm_topics_${MTAG}_k40"; SCRIPT=list_compliance/lm.py; M="$LM_M"
               ARGS="--model $MODEL --rule topics --k 40 --seeds 3" ;;
    lm_groups_k5|lm_groups_k20)   # the same rule, a shorter list. SL does not depend on k: report.py borrows sl / slt from lm_groups
               SUB="lm_groups_${MTAG}_k${1#lm_groups_k}"; SCRIPT=list_compliance/lm.py; M="$LM_K"
               ARGS="--model $MODEL --rule groups --k ${1#lm_groups_k} --seeds 4" ;;
    lm_qwen)   SUB="lm_groups_Qwen2.5-0.5B_k40"; SCRIPT=list_compliance/lm.py; M="$LM_SMALL"   # another family and tokenizer (151k tokens)
               ARGS="--model Qwen/Qwen2.5-0.5B --rule groups --k 40 --seeds 4" ;;
    lm_groups_ce)   # fine-tuning on new text (next-token loss) while the rule is learned, as in the CPU pilot
               SUB="lm_groups_${MTAG}_k40_ce"; SCRIPT=list_compliance/lm.py; M="$LM_SMALL"
               ARGS="--model $MODEL --rule groups --k 40 --seeds 3 --anchor ce" ;;
    *) echo "unknown grid '$1' (slate_k<k>, lm_groups, lm_groups_k5, lm_groups_k20, lm_topics, lm_qwen, lm_groups_ce)" >&2; return 1 ;;
  esac
  [[ "${DATA:-ml-1m}" != ml-1m ]] && SUB="${SUB/ml-1m/$DATA}"
  if [[ "${SMOKE:-0}" == 1 ]]; then
    LISTS="lists_smoke"; M="none sl10 casperL0.1 slk30"
    [[ "$SCRIPT" == *slate.py ]] && ARGS+=" --seeds 2 --steps 200 --held-out 500" \
      || ARGS="${ARGS/--model $MODEL/--model HuggingFaceTB/SmolLM2-135M} --seeds 2 --steps 20 --batch 4 --eval-batches 2 --gen-prompts 8 --gen-tokens 8 --train-tokens 300000"
    [[ "$SCRIPT" == *lm.py ]] && SUB="${SUB/$MTAG/SmolLM2-135M}"
    [[ "$1" == lm_groups_k* ]] && M="casperL0.1 slk30"
    [[ "$1" == lm_qwen ]] && ARGS="${ARGS/--model HuggingFaceTB\/SmolLM2-135M/--model Qwen/Qwen2.5-0.5B}"
  fi
  [[ -n "${METHODS:-}" ]] && M="$METHODS"
  return 0
}

echo "[$(date +%T)] list compliance | grids: $GRIDS | gpu ${GPU:-default} | python $PY"
for gname in $GRIDS; do
  grid "$gname" || exit 1
  for m in $M; do
    dir="$RUNS_ROOT/$LISTS/$SUB/$m"
    [[ -n "$GPU" && ! -f "$dir/DONE" && "${DRY_RUN:-0}" != 1 ]] && gpu_wait "$GPU" "$HEADROOM_GB"
    read -r -a args <<< "$ARGS"
    run_one "$dir" "$PY" "$SCRIPT" "${args[@]}" --method "$m" --out "$dir"
  done
done
if [[ "${DRY_RUN:-0}" != 1 ]]; then
  "$PY" list_compliance/report.py --runs "$RUNS_ROOT/$LISTS" > /dev/null && echo "[$(date +%T)] report: $RUNS_ROOT/$LISTS/report.md"
fi
finish_runs
