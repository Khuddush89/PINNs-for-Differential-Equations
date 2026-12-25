#!/usr/bin/env bash
# Re-run every Chapter 5 program, capture its output for the book
# (numerical_results/chapter05/*.txt), regenerate all figures and check
# the numbers quoted in the text.  The training runs take between one and
# about twenty minutes each on one core; the programs are independent,
# so set JOBS=8 to run eight at a time.
set -euo pipefail
cd "$(dirname "$0")"
OUT=../../numerical_results/chapter05
mkdir -p "$OUT"
PROGS="pde_pinn fd_pde poisson_compare helmholtz neumann_poisson convdiff2d eigen_laplace interface \
heat_compare advection wave wave_march heat_inverse laplace_lshape lshape_enriched poisson_disk \
burgers burgers_inverse schrodinger schrodinger_linear kovasznay taylor_green poisson_highdim \
nonlinear_poisson fisher_kpp seed_study sampling_study burgers_adaptive fourier_features \
heat_parametric heat2d exercise_solutions"
echo $PROGS | tr ' ' '\n' | xargs -P "${JOBS:-1}" -I{} sh -c 'echo "running {}.py"; python3 {}.py > '"$OUT"'/{}.txt'
python3 make_figures.py
if [ -d ../../chapters ]; then python3 verify_text_numbers.py > "$OUT/verify_text_numbers.txt"; else echo "book text not in this repository: skipping verify_text_numbers.py"; fi
rm -rf __pycache__
# The solutions manual takes exercise numbers from the compiled book:
# after compiling chapter05_only.tex or main.tex run
#   python3 solutions_manual/resolve_labels.py   (from the project root)
