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

* Describe any change to a numerical method, default setting or reported diagnostic.
  Keep the code and manuscript explanation consistent.
* Preserve the archived measurements when checking a change. Use
  `python scripts/repeat.py chapterNN/program.py` for a separate source snapshot and
  output record. Report meaningful changes in accuracy or method ranking as well as
  exit status. Timing or rounding differences alone need not be defects.
* Replace a published reference record only as an intentional revision, keeping the
  previous record and recording the new source, environment and settings.
* Keep the conventions of the book: double precision (`torch.float64`), a fixed seed, and plain
  NumPy/SciPy/PyTorch without additional dependencies.
* Figures are black and white, drawn by the chapter's `make_figures.py`.
* British English is used in comments and documentation.

## 📬 Pull requests

1. Fork the repository and create a branch.
2. Rerun the affected programs and include their verification records. If a figure or
   shared helper changes, also check the dependent programs or figure builder. Use a
   working copy for chapter shell runners, which overwrite their output folders.
3. Describe the change and the reason for it in the pull request.

By contributing you agree that your contribution is released under the MIT Licence of this repository.
