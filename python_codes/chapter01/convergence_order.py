# Program 1.10: observed order of convergence at x = 1 for y' = x + y
import numpy as np
from one_step_methods import euler_step, heun_step, rk4_step, solve

f = lambda x, y: x + y
exact = 2*np.e - 2
for name, step in [("Euler", euler_step), ("Heun", heun_step),
                   ("RK4", rk4_step)]:
    print(name); prev = None
    for N in [10, 20, 40, 80, 160]:
        _, y = solve(step, f, 0.0, 1.0, 1.0/N, N)
        err = abs(y[-1] - exact)
        p = f"{np.log2(prev/err):.4f}" if prev else "   -  "
        print(f"  h = {1/N:.5f}  error = {err:.4e}  order = {p}")
        prev = err
