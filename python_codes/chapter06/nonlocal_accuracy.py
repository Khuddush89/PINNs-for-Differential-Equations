# Program 6.19: accuracy and cost of four approximations of the Caputo derivative
# of order a = 0.5 on [0, 1]: L1 (uniform and graded, r = 3), Grunwald-Letnikov
# applied to u - u(0), and Gauss-Jacobi quadrature of int (t-s)^{-a} u'(s) ds
# (Q nodes per point, derivative u' exact).  Test functions:
#   u1 = t^2:        D^a u1 = 2 t^{2-a}/Gamma(3-a)          (smooth)
#   u2 = sin t:      D^a u2 = t^{1-a} E_{2,2-a}(-t^2)        (smooth)
#   u3 = t^a:        D^a u3 = Gamma(1+a)                     (singular derivative)
# Errors are maxima over the grid points t_n > 0 (Gauss-Jacobi: the uniform points).
import math, time, numpy as np
from frac_lib import ml, l1_matrix, gl_weights, jacobi01

a = 0.5; G = math.gamma
funcs = {"t^2": (lambda t: t**2, lambda t: 2*t, lambda t: 2*t**(2 - a)/G(3 - a)),
         "sin t": (np.sin, np.cos, lambda t: t**(1 - a)*ml(2, -t**2, 2 - a)),
         "t^a": (lambda t: t**a, lambda t: a*t**(a - 1), lambda t: G(1 + a) + 0*t)}
def gl(u, N):
    t = np.linspace(0, 1, N + 1); g = gl_weights(a, N); v = u(t) - u(t[:1])
    return t, np.array([np.dot(g[:n+1], v[n::-1]) for n in range(N + 1)])*N**a
def gj(du, t, Q):
    s, w = jacobi01(Q, -a, 0.0)                         # int_0^t (t-x)^-a u'(x) dx = t^(1-a) int_0^1 (1-s)^-a u'(t s) ds
    return t**(1 - a)*(du(np.outer(t, s)) @ w)/G(1 - a)
print("function   N     L1 uniform   L1 graded    GL           Gauss-Jacobi (Q = 16)")
for name, (u, du, Du) in funcs.items():
    for N in (64, 256, 1024):
        tu = np.linspace(0, 1, N + 1); tg = tu**3
        e1 = np.abs(l1_matrix(a, tu) @ u(tu) - Du(tu))[1:].max()
        e2 = np.abs(l1_matrix(a, tg) @ u(tg) - Du(tg))[1:].max()
        t, v = gl(u, N); e3 = np.abs(v - Du(t))[1:].max()
        e4 = np.abs(gj(du, tu[1:], 16) - Du(tu[1:])).max()
        print(f"{name:7s} {N:5d}     {e1:.3e}    {e2:.3e}    {e3:.3e}    {e4:.3e}")
print("cost: seconds to evaluate D^a u at all N grid points (u = sin t)")
print("    N     L1 (matrix-vector, matrix given)   GL      Gauss-Jacobi Q = 16")
for N in (1000, 2000, 4000):
    tu = np.linspace(0, 1, N + 1)
    A = l1_matrix(a, tu) if N <= 2000 else None
    if A is not None:
        t0 = time.time(); A @ np.sin(tu); c1 = f"{time.time() - t0:.4f}"
    else:
        c1 = "(matrix not formed)"
    t0 = time.time(); gl(np.sin, N); c2 = time.time() - t0
    t0 = time.time(); gj(np.cos, tu[1:], 16); c3 = time.time() - t0
    print(f"  {N:4d}      {c1:>19s}            {c2:.4f}       {c3:.4f}")
