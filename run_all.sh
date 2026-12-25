#!/usr/bin/env bash
# Rerun the programs of the book and rewrite numerical_results/ and figures/.
#   bash run_all.sh            all chapters
#   bash run_all.sh 3 5        Chapters 3 and 5 only
#   JOBS=8 bash run_all.sh 6   run up to 8 programs at a time (Chapters 4-7)
# Afterwards, `git status numerical_results figures` shows what changed.
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg
chapters=("$@")
[ ${#chapters[@]} -eq 0 ] && chapters=(1 2 3 4 5 6 7)
for c in "${chapters[@]}"; do
  d=$(printf "python_codes/chapter%02d" "$c")
  [ -f "$d/run_all.sh" ] || { echo "no such chapter: $c" >&2; exit 1; }
  echo "=== Chapter $c ==="
  start=$SECONDS
  bash "$d/run_all.sh"
  echo "=== Chapter $c done in $((SECONDS - start)) s ==="
done
