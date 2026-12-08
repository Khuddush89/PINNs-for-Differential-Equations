# Program 6.2: convergence of the L1 scheme (uniform and graded meshes) and
# of the fractional Adams predictor-corrector for D^a u = -u + f, u(0) = u0,
# a = 0.5, on [0, 1].  Problem A has the smooth solution u = 1 + t^2;
# problem B has u = E_a(-t^a), which behaves like 1 - t^a/Gamma(1+a).
import math, numpy as np
from frac_lib import ml, l1_matrix, adams_pc

a, T = 0.5, 1.0
probs = {"A": (lambda t: 1 + t**2, lambda t: 2*t**(2 - a)/math.gamma(3 - a) + 1 + t**2),
         "B": (lambda t: ml(a, -t**a), lambda t: 0*t)}
def l1_solve(t, f, u0):
    A = l1_matrix(a, t); n = len(t)
    M = A[1:, 1:] + np.eye(n - 1); rhs = f(t[1:]) - A[1:, 0]*u0
    return np.concatenate([[u0], np.linalg.solve(M, rhs)])
r = (2 - a)/a
for p, (ue, f) in probs.items():
    print(f"problem {p}: maximum error on the grid, a = {a}; graded mesh t_j = (j/N)^3")
    print("    N   L1 uniform  order   L1 graded  order   Adams PC  order")
    prev = None
    for N in (16, 32, 64, 128, 256, 512):
        tu = np.linspace(0, T, N + 1); tg = T*(np.arange(N + 1)/N)**r
        e1 = np.abs(l1_solve(tu, f, ue(np.array([0.0]))[0]) - ue(tu)).max()
        e2 = np.abs(l1_solve(tg, f, ue(np.array([0.0]))[0]) - ue(tg)).max()
        tt, y = adams_pc(a, lambda t, y: -y + f(np.array([t]))[0], ue(np.array([0.0]))[0], T, N)
        e3 = np.abs(y - ue(tt)).max()
        e = (e1, e2, e3)
        o = ["      " if prev is None else f"{math.log2(prev[i]/e[i]):6.2f}" for i in range(3)]
        print(f"  {N:3d}   {e1:.3e} {o[0]}   {e2:.3e} {o[1]}   {e3:.3e} {o[2]}")
        prev = e
