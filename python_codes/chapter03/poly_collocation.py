# Program 3.3: least-squares collocation with polynomial trial functions
#   u' + u = 0, u(0) = 1 on [0,1],  u = 1 + a_1 t + ... + a_n t^n,
# 21 equally spaced collocation points; error against exp(-t).
import numpy as np

t = np.linspace(0, 1, 21)
tt = np.linspace(0, 1, 1001)
print("  n    loss          max error on [0,1]")
for n in range(1, 9):
    j = np.arange(1, n + 1)
    # residual of t^j is j t^(j-1) + t^j; the constant 1 contributes 1
    A = j*t[:, None]**(j - 1) + t[:, None]**j
    a, *_ = np.linalg.lstsq(A, -np.ones_like(t), rcond=None)
    loss = np.mean((A @ a + 1)**2)
    err = np.abs(1 + (tt[:, None]**j) @ a - np.exp(-tt)).max()
    print(f"  {n}    {loss:.3e}     {err:.3e}")
