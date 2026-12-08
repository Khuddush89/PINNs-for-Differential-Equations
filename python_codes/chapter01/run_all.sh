#!/usr/bin/env bash
# Re-run every Chapter 1 program, capture its output for the book
# (numerical_results/chapter01/*.txt) and regenerate all figures.
set -euo pipefail
cd "$(dirname "$0")"
OUT=../../numerical_results/chapter01
mkdir -p "$OUT"
for p in picard_iteration one_step_methods stiff_euler fd_derivative fd_bvp \
         shooting_secant heat_ftcs least_squares optimisation \
         convergence_order torch_collocation exercise_solutions; do
  echo "running $p.py"
  python3 "$p.py" > "$OUT/$p.txt"
done
python3 make_figures.py
if [ -d ../../chapters ]; then python3 verify_text_numbers.py > "$OUT/verify_text_numbers.txt"; else echo "book text not in this repository: skipping verify_text_numbers.py"; fi
