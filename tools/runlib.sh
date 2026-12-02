# Shared helpers for the experiment run scripts. Source after setting ROOT.
# One folder per run under $RUNS_ROOT with train.log inside; finished runs are
# marked DONE and skipped on relaunch (FORCE=1 reruns); DRY_RUN=1 only prints.
# train.log is appended to, so a restarted run keeps the log of earlier attempts.
# A run holds an flock on <dir>/.lock while it trains, so a second process
# working through the same grid (e.g. a worker on another GPU) skips it instead
# of training alongside it.
RUNS_ROOT="${RUNS_ROOT:-$ROOT/runs}"
if [[ -z "${PY:-}" ]]; then
  if [[ -x "$ROOT/.venv/bin/python" ]]; then PY="$ROOT/.venv/bin/python"; else PY=python; fi
fi
RUN_FAILURES=0

run_commit() {  # commit of $1, reading .git directly when git is not on PATH
  git -C "$1" describe --always --dirty 2>/dev/null && return
  local head; head=$(cat "$1/.git/HEAD" 2>/dev/null) || return
  case "$head" in
    "ref: "*) cut -c1-12 "$1/.git/${head#ref: }" 2>/dev/null ;;
    *) printf '%.12s\n' "$head" ;;
  esac
}

run_one() {
  local dir=$1; shift
  if [[ "${FORCE:-0}" != 1 && -f "$dir/DONE" ]]; then
    echo "[$(date +%T)] skip   $dir (DONE)"; return 0
  fi
  if [[ "${DRY_RUN:-0}" == 1 ]]; then
    echo "[dry-run] $dir"; printf '   '; printf ' %q' "$@"; echo; return 0
  fi
  mkdir -p "$dir"
  local lock_fd
  exec {lock_fd}>"$dir/.lock"
  if ! flock -n "$lock_fd"; then
    exec {lock_fd}>&-
    echo "[$(date +%T)] busy   $dir (another process is training it)"; return 0
  fi
  if [[ "${FORCE:-0}" != 1 && -f "$dir/DONE" ]]; then
    exec {lock_fd}>&-
    echo "[$(date +%T)] skip   $dir (DONE)"; return 0
  fi
  { echo "# $(date '+%F %T') host=$(hostname) gpu=${CUDA_VISIBLE_DEVICES:-unset} commit=$(run_commit "$ROOT")"
    printf '#'; printf ' %q' "$@"; echo; } >> "$dir/train.log"
  echo "[$(date +%T)] start  $dir"
  local t0=$SECONDS
  if "$@" >> "$dir/train.log" 2>&1; then  # the child inherits the lock fd, so the lock lives as long as it does
    touch "$dir/DONE"; echo "[$(date +%T)] done   $dir ($(( (SECONDS - t0) / 60 )) min)"
  else
    local rc=$?
    RUN_FAILURES=$((RUN_FAILURES + 1))
    echo "[$(date +%T)] FAILED $dir (exit $rc, see train.log)"
  fi
  exec {lock_fd}>&-
}

finish_runs() {
  if (( RUN_FAILURES > 0 )); then echo "$RUN_FAILURES run(s) failed; relaunch to retry them"; return 1; fi
}

# ---- shared GPUs ---------------------------------------------------------------
# The GPUs are shared with other users, so a run waits until its GPU has enough
# free memory. With MEM_GB > 0, JAX then reserves that share up front so nobody can
# take it mid-run; with MEM_GB = 0 (the default) nothing is reserved and JAX takes
# memory as the run needs it. A run that still hits a GPU memory error is retried by the caller
# (see tasks/navix/run_casper.sh) with fewer seeds at a time.
GPU_MEMORY_ERRORS='resource_exhausted|out of memory|cusolver internal error|cublas_status_alloc_failed|cublas_status_not_initialized|cuda_error_out_of_memory|cudnn_status_alloc_failed'

gpu_memory() {  # GPU -> "free total" in MiB; fails when nvidia-smi is unavailable
  command -v nvidia-smi >/dev/null 2>&1 || return 1
  nvidia-smi -i "$1" --query-gpu=memory.free,memory.total --format=csv,noheader,nounits 2>/dev/null \
    | head -n 1 | tr -d ' ' | tr ',' ' '
}

gpu_wait() {  # GPU NEED_GB: block until the GPU has NEED_GB free (returns at once without nvidia-smi)
  local need free total said=0
  need=$(awk -v g="$2" 'BEGIN { printf "%d", g * 1024 }')
  while read -r free total < <(gpu_memory "$1") && [[ -n "$free" ]] && (( free < need )); do
    (( said )) || echo "[$(date +%T)] gpu $1: $free MiB free, waiting for $need MiB"
    said=1; sleep 30
  done
  (( said )) && echo "[$(date +%T)] gpu $1: memory available"
  return 0
}

gpu_reserve() {  # GPU MEM_GB HEADROOM_GB: wait for MEM_GB + HEADROOM_GB free, then have JAX reserve MEM_GB
  # MEM_GB = 0: no reservation; JAX allocates GPU memory as the run needs it (no cap)
  gpu_wait "$1" "$(awk -v a="$2" -v b="$3" 'BEGIN { print a + b }')"
  local free total
  if awk -v m="$2" 'BEGIN { exit !(m > 0) }' && read -r free total < <(gpu_memory "$1") && [[ -n "$total" ]]; then
    export XLA_PYTHON_CLIENT_PREALLOCATE=true
    XLA_PYTHON_CLIENT_MEM_FRACTION=$(awk -v m="$2" -v t="$total" \
      'BEGIN { f = m * 1024 / t + 0.002; if (f > 0.9) f = 0.9; printf "%.4f", f }')
    export XLA_PYTHON_CLIENT_MEM_FRACTION
  else
    export XLA_PYTHON_CLIENT_PREALLOCATE=false
    unset XLA_PYTHON_CLIENT_MEM_FRACTION
  fi
}
