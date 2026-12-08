# Program 3.2: a "PINN" whose trial function is linear in its parameters:
#   u' + u = 0, u(0) = 1, trial u = 1 + a t + b t^2 (hard constraint),
# residual minimised in the least-squares sense at t = 0, 0.5, 1
import numpy as np

t = np.array([0.0, 0.5, 1.0])
# residual r(t) = 1 + a(1 + t) + b(2t + t^2) = A [a, b] - rhs
A = np.column_stack([1 + t, 2*t + t**2]); rhs = -np.ones_like(t)
print("normal matrix A^T A =", (A.T @ A).tolist(), " A^T rhs =", (A.T @ rhs).tolist())
a, b = np.linalg.solve(A.T @ A, A.T @ rhs)
res = A @ np.array([a, b]) - rhs
print(f"a = {a:.6f},  b = {b:.6f}")
print(f"residuals at collocation points: {res.round(6)},  loss = {np.mean(res**2):.6e}")
for s in (0.5, 1.0):
    print(f"u({s}) = {1 + a*s + b*s**2:.6f}   exact {np.exp(-s):.6f}")
