# Program 3.9: soft versus hard imposition of an initial condition for
#   u' + u = 0, u(0) = 1, linear trial u = a + b t, points t = 0, 0.5, 1.
# Soft: minimise (1/3) sum r(t_i)^2 + lam (a - 1)^2;  hard: a = 1 fixed.
import numpy as np

t = np.array([0.0, 0.5, 1.0]); s = 1 + t          # r(t) = a + b (1 + t)
def soft(lam):
    # normal equations of the quadratic loss in (a, b)
    M = np.array([[2/3*3 + 2*lam, 2/3*s.sum()],
                  [2/3*s.sum(),   2/3*(s**2).sum()]])
    return np.linalg.solve(M, np.array([2*lam, 0.0]))
b_hard = -s.sum()/(s**2).sum()
print(f"hard constraint: a = 1, b = {b_hard:.6f}, u(1) = {1 + b_hard:.6f}")
print("     lam        a          b        u(0)-1      u(1)")
for lam in (0.01, 0.1, 1.0, 10.0, 100.0, 1e4):
    a, b = soft(lam)
    print(f"{lam:8g}   {a:.6f}  {b:.6f}  {a - 1: .2e}   {a + b:.6f}")
print(f"exact u(1) = {np.exp(-1):.6f}")
