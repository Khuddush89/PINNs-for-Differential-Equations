#!/usr/bin/env bash
# Re-run every Chapter 3 program, capture its output for the book
# (numerical_results/chapter03/*.txt), regenerate all figures and
# check the numbers quoted in the text.  Takes about ten minutes on one core.
set -euo pipefail
cd "$(dirname "$0")"
OUT=../../numerical_results/chapter03
mkdir -p "$OUT"
for p in hand_residual linear_collocation poly_collocation pinn_ode inverse_decay \
         grad_balance sampling adaptive_sampling linear_soft_hard distance_function \
         hard_soft_poisson hp_activation hp_learning_rate hp_collocation \
         spectral_bias error_bound_check pinn_poisson pinn_poisson2d \
         pinn_burgers_steady pinn_heat exercise_solutions; do
  echo "running $p.py"
  python3 "$p.py" > "$OUT/$p.txt"
done
python3 make_figures.py
if [ -d ../../chapters ]; then python3 verify_text_numbers.py > "$OUT/verify_text_numbers.txt"; else echo "book text not in this repository: skipping verify_text_numbers.py"; fi
rm -rf __pycache__
