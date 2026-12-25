#!/usr/bin/env bash
# Re-run every Chapter 7 program, capture its output for the book
# (numerical_results/chapter07/*.txt), regenerate all figures and check
# the numbers quoted in the text.  The training runs take from a few
# seconds to about four minutes each on one core (single-threaded torch,
# float64); the programs are independent, so set JOBS=8 to run eight at a
# time. Timings and trained numerical values can vary across environments
# even with fixed seeds; compare errors, settings and method rankings.
set -euo pipefail
cd "$(dirname "$0")"
OUT=../../numerical_results/chapter07
mkdir -p "$OUT"
export OMP_NUM_THREADS=1
PROGS="pinn_lib inv_ode inv_identifiability inv_coeff adaptive_sampling loss_balance \
domain_decomp domain_decomp_2d vpinn gpinn hybrid_fd_inverse hybrid_ude hybrid_correction deeponet \
fno case_sir case_beam \
seed_study exercise_solutions"
echo $PROGS | tr ' ' '\n' | xargs -P "${JOBS:-1}" -I{} sh -c 'echo "running {}.py"; python3 {}.py > '"$OUT"'/{}.txt'
python3 make_figures.py
if [ -d ../../chapters ]; then python3 verify_text_numbers.py > "$OUT/verify_text_numbers.txt"; else echo "book text not in this repository: skipping verify_text_numbers.py"; fi
rm -rf __pycache__
# The solutions manual takes exercise numbers from the compiled book:
# after compiling chapter07_only.tex or main.tex run
#   python3 solutions_manual/resolve_labels.py 07   (from the project root)
