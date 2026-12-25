#!/usr/bin/env bash
# Re-run every Chapter 6 program, capture its output for the book
# (numerical_results/chapter06/*.txt), regenerate all figures and check
# the numbers quoted in the text.  The training runs take from a few
# seconds to about two minutes each on one core (single-threaded torch);
# the programs are independent, so set JOBS=8 to run eight at a time.
# dde_lib.py is a library (Program 6.8) and is not run on its own.
set -euo pipefail
cd "$(dirname "$0")"
OUT=../../numerical_results/chapter06
mkdir -p "$OUT"
export OMP_NUM_THREADS=1
PROGS="frac_lib l1_convergence fode_pinn fode_riccati fode_inverse tfde sfde \
dde_steps dde_hutchinson dde_stability dde_inverse ide_volterra ide_chain ide_fredholm \
pantograph state_dependent iterative nonlocal_accuracy soe seed_study exercise_solutions"
echo $PROGS | tr ' ' '\n' | xargs -P "${JOBS:-1}" -I{} sh -c 'echo "running {}.py"; python3 {}.py > '"$OUT"'/{}.txt'
python3 make_figures.py
if [ -d ../../chapters ]; then python3 verify_text_numbers.py > "$OUT/verify_text_numbers.txt"; else echo "book text not in this repository: skipping verify_text_numbers.py"; fi
rm -rf __pycache__
# The solutions manual takes exercise numbers from the compiled book:
# after compiling chapter06_only.tex or main.tex run
#   python3 solutions_manual/resolve_labels.py 06   (from the project root)
