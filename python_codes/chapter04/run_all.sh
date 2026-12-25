#!/usr/bin/env bash
# Re-run every Chapter 4 program, capture its output for the book
# (numerical_results/chapter04/*.txt), regenerate all figures and check
# the numbers quoted in the text.  Takes about half an hour on one core
# (the programs are independent; set JOBS=8 to run eight at a time).
set -euo pipefail
cd "$(dirname "$0")"
OUT=../../numerical_results/chapter04
mkdir -p "$OUT"
PROGS="ode_pinn classical decay_pinn linear_first_order second_order_ivp \
oscillator_periods nonlinear_ivp time_marching pendulum bvp_linear \
convection_diffusion bratu lotka_volterra lv_inverse masses stiffness_demo \
stiff_linear_pinn prothero_robinson vanderpol convergence compare_methods seed_study \
parametric_decay exercise_solutions"
echo $PROGS | tr ' ' '\n' | xargs -P "${JOBS:-1}" -I{} sh -c 'echo "running {}.py"; python3 {}.py > '"$OUT"'/{}.txt'
python3 make_figures.py
if [ -d ../../chapters ]; then python3 verify_text_numbers.py > "$OUT/verify_text_numbers.txt"; else echo "book text not in this repository: skipping verify_text_numbers.py"; fi
rm -rf __pycache__
