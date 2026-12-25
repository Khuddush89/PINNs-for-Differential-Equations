# Reproducing the examples

Use Python 3 and install the dependencies from requirements.txt. The repeat runs used Python 3.12.16, NumPy 2.3.5, SciPy 1.17.0, SymPy 1.14.0, Matplotlib 3.10.8, mpmath 1.3.0 and PyTorch 2.16.0+cpu. This records one environment. Other compatible versions can give different trajectories.

## What the records mean

| Program | Diagnostic |
| --- | --- |
| 2.19 | The reported training and validation errors now use the same state after the update. The earlier record is original_overfitting.txt. |
| 3.4 | Each logged pair belongs to the pre-update state. Test predictions use the returned model. |
| 3.6 | The magnitude of the boundary error changed considerably. In both runs the capped scheme gave the smallest maximum error. |
| 7.4 | At 1% noise the ordering of coefficient errors away from the midpoint reversed. Report the noise draw and both network seeds. |
| 7.14 | The printed historical MSE used the last pre-update state. The current program recomputes it at the final parameters. |
| 7.15 | The archived loss used the last mini-batch. The current code reports the full training-set mean after the final update. The reference solver filters the product spectrum. This does not guarantee complete dealiasing. |

In L-BFGS, several closure evaluations may belong to a single optimisation step. The final history entry is an evaluation and can differ from a recomputed objective. Timings depend on load. Compare accuracy at an agreed tolerance before comparing cost.

## Independent studies

Run `python projects/ex6_22.py` to compare three mixed delay-advance PINNs with the exact solution on a separate 2001-point test grid. Its output includes all seeds, settings, final objectives and residual/error diagnostics; exact interior values are used only for testing. Run `python projects/ex6_31.py` to compare three method-of-steps networks against two RK4 grids. Run `python projects/ex7_39.py` for the synthetic weighted inverse problem and its uncertainty calculation. All three scripts print their measurements. Matching text files preserve the recorded observations.

## Checks

Run `python scripts/check_records.py` to check specific columns of the archived pairs. This compares records without training. Use `python scripts/repeat.py chapter03/hand_residual.py` for a small test with separate outputs. For a full chapter, use the shell runner in a working copy. Chapter runners rewrite output files and figures. Printing versions or matching stdout does not establish the correctness of the equations.
