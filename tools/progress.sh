#!/usr/bin/env bash
# Status of every run of a grid: done (with its time), training (with its last progress line),
# stopped (crashed or killed: its last log line), or waiting.
# Usage:  bash tools/progress.sh RUNS_DIR [METHOD...]
#   e.g.  bash tools/progress.sh runs/pgx/seaquest/a18_surface
#         bash tools/progress.sh runs/pgx/seaquest/a18_surface casper30 casper100 casper300
#         watch -n 60 bash tools/progress.sh runs/pgx/seaquest/a18_surface      (refreshes every minute)
# Without METHODs: every run folder in RUNS_DIR (runs not started yet have no folder).
# "training" means a worker holds the run's lock (see tools/runlib.sh), so a crashed run shows as stopped.
set -uo pipefail
dir=${1:?usage: bash tools/progress.sh RUNS_DIR [METHOD...]}; shift
if (( $# )); then methods=("$@")
else methods=(); for d in "$dir"/*/; do [[ -d "$d" ]] && methods+=("$(basename "$d")"); done; fi
n_done=0
for m in "${methods[@]}"; do
  d="$dir/$m"; log="$d/train.log"
  if [[ -f "$d/DONE" ]]; then
    n_done=$((n_done + 1))
    printf '%-12s done      %s\n' "$m" "$(grep -oE 'in [0-9.]+ min' "$log" 2>/dev/null | tail -n 1)"
  elif [[ -f "$d/.lock" ]] && ! flock -n "$d/.lock" true 2>/dev/null; then
    last=$(grep -E '^\[seeds .*\] update|^devices|retrying' "$log" 2>/dev/null | tail -n 1)
    [[ "$last" == devices* ]] && last="compiling (no progress line yet)"
    printf '%-12s training  %s\n' "$m" "${last:-starting}"
  elif [[ -f "$log" ]]; then
    printf '%-12s stopped   %s\n' "$m" "$(grep -v '^\s*$' "$log" | tail -n 1 | cut -c1-150)"
  else
    printf '%-12s waiting\n' "$m"
  fi
done
echo "$n_done / ${#methods[@]} runs done"
