# 🤝 Contributing

Thank you for helping to improve the companion code of
*Physics-Informed Neural Networks for Differential Equations*.

## 🐞 Reporting a problem

Please open an issue and include

* the program (for example `python_codes/chapter05/burgers.py`, Program 5.17 in the book);
* what you expected and what you obtained (paste the output, or the `git diff` of the recorded output);
* the output of `python scripts/print_versions.py`.

Misprints in the book itself are also welcome as issues; please give the page, the equation or
example number and the suggested correction.

## 🔧 Changing the code

* The programs are printed in the book, so changes are kept small and should not alter the printed
  output. A change that does alter an output must update the file in `numerical_results/` produced by
  rerunning the chapter (`bash run_all.sh N`).
* Keep the conventions of the book: double precision (`torch.float64`), a fixed seed, and plain
  NumPy/SciPy/PyTorch without additional dependencies.
* Figures are black and white, drawn by the chapter's `make_figures.py`.
* British English is used in comments and documentation.

## 📬 Pull requests

1. Fork the repository and create a branch.
2. Rerun the chapters you touched and commit the updated outputs together with the code.
3. Describe the change and the reason for it in the pull request.

By contributing you agree that your contribution is released under the MIT Licence of this repository.
