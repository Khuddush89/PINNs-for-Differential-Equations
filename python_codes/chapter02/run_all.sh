#!/usr/bin/env bash
# Re-run every Chapter 2 program, capture its output for the book
# (numerical_results/chapter02/*.txt), regenerate all figures and
# check the numbers quoted in the text.
set -euo pipefail
cd "$(dirname "$0")"
OUT=../../numerical_results/chapter02
mkdir -p "$OUT"
for p in perceptron activation_check relu_interpolation deep_relu_square \
         forward_backward torch_backprop_check gradient_check network_derivatives \
         dual_numbers reverse_mode torch_autograd_graph ad_loops sgd_regression \
         optimisers lbfgs_adam initialisation numpy_mlp torch_mlp overfitting \
         exercise_solutions; do
  echo "running $p.py"
  python3 "$p.py" > "$OUT/$p.txt"
done
python3 make_figures.py
if [ -d ../../chapters ]; then python3 verify_text_numbers.py > "$OUT/verify_text_numbers.txt"; else echo "book text not in this repository: skipping verify_text_numbers.py"; fi
rm -rf __pycache__
