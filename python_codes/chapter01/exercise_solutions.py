"""Numerical answers for the Chapter 1 exercises (used in the
solutions manual).  Run:  python3 exercise_solutions.py"""
import numpy as np
from math import comb
from scipy.integrate import solve_ivp
from one_step_methods import euler_step, heun_step, rk4_step, solve

E = np.e
print("Armijo example: f=x^2+5y^2 from (2,1)")
p = np.array([2.0, 1.0]); gp = np.array([4.0, 10.0]); d = -gp; a = 1.0
fq = lambda p: p[0]**2 + 5*p[1]**2
while fq(p + a*d) > fq(p) + 0.1*a*gp@d:
    print(f"  reject alpha={a}: f={fq(p + a*d):.4f} > {fq(p) + 0.1*a*gp@d:.4f}")
    a /= 2
print(f"  accept alpha={a}: point {p + a*d}, f={fq(p + a*d):.4f}"
      f" <= {fq(p) + 0.1*a*gp@d:.4f}")

f9 = lambda x, y: y - x; ex9 = lambda x: np.exp(x) + x + 1
print("Ex 1.9  Euler :", solve(euler_step, f9, 0, 2.0, 0.1, 2)[1],
      " exact y(0.2) =", ex9(0.2))
h = 0.1
print("Ex 1.10 central f'' sin at pi/4:",
      (np.sin(np.pi/4 + h) - 2*np.sin(np.pi/4) + np.sin(np.pi/4 - h))/h**2,
      " exact", -np.sin(np.pi/4))
print("Ex 1.11 P(1.5) =", 0.5*np.log(2), " ln 1.5 =", np.log(1.5))
print("Ex 1.13 Heun  :", solve(heun_step, f9, 0, 2.0, 0.1, 2)[1])
x, y = 0.0, 2.0; hh = 0.2
k1 = f9(x, y); k2 = f9(x + hh/2, y + hh/2*k1); k3 = f9(x + hh/2, y + hh/2*k2)
k4 = f9(x + hh, y + hh*k3)
print("Ex 1.14 RK4 k:", k1, k2, k3, k4, " y1 =",
      y + hh/6*(k1 + 2*k2 + 2*k3 + k4), " exact", ex9(0.2))
# 1.18  y''=-1, h = 1/4
n = 3; hh = 0.25
A = np.diag([-2.0]*n) + np.diag([1.0]*(n-1), 1) + np.diag([1.0]*(n-1), -1)
yy = np.linalg.solve(A, -hh**2*np.ones(n)); xs = np.array([.25, .5, .75])
print("Ex 1.18 FD   :", yy, " exact", xs*(1 - xs)/2)
print("Ex 1.19 y1 = sinh(1)/2.25 =", np.sinh(1)/2.25, " exact", np.sinh(0.5))
# 1.21 exponential fit
xd = np.array([0, 1, 2, 3.0]); yd = np.array([2.0, 3.0, 4.6, 6.9])
B = np.column_stack([np.ones(4), xd])
c = np.linalg.lstsq(B, np.log(yd), rcond=None)[0]
print("Ex 1.21 ln a, b =", c, " a =", np.exp(c[0]))
print("        sums:", xd.sum(), (xd**2).sum(), np.log(yd).sum(),
      (xd*np.log(yd)).sum())
# 1.24 GD 1-D
xk = 0.0; seq = []
for k in range(5):
    xk = xk - 0.25*(2*xk - 4); seq.append(xk)
print("Ex 1.24 GD    :", seq)
xk = 1.0; seq = []
for k in range(4):
    xk = xk - (xk**2 - 2)/(2*xk); seq.append(xk)
print("Ex 1.25 Newton:", [f"{v:.12f}" for v in seq], np.sqrt(2))
print("Ex 1.28 Euler y(1) =", 1.1**10, " error", E - 1.1**10,
      " bound", 0.05*E*(E - 1))
# 1.30 RK4 real stability limit
from scipy.optimize import brentq
R4 = lambda z: 1 + z + z**2/2 + z**3/6 + z**4/24
print("Ex 1.30 RK4 real interval left end:", brentq(lambda z: abs(R4(z)) - 1, -3, -2))
# 1.31 Lotka-Volterra
F = lambda t, u: np.array([u[0] - u[0]*u[1], -u[1] + u[0]*u[1]])
V = lambda u: u[0] - np.log(u[0]) + u[1] - np.log(u[1])
for hh in [0.1, 0.05, 0.025, 0.0125]:
    N = int(round(10/hh)); _, U = solve(rk4_step, F, 0.0, [2.0, 1.0], hh, N)
    print(f"Ex 1.31 h={hh}: u(10) = {U[-1]}, |V(10)-V(0)| = "
          f"{abs(V(U[-1]) - V(U[0])):.3e}")
# 1.32 FD for y'' = -pi^2 sin(pi x)
prev = None
for N in [8, 16, 32, 64]:
    hh = 1/N; xs = np.linspace(0, 1, N + 1)[1:-1]; n = N - 1
    A = np.diag([-2.0]*n) + np.diag([1.0]*(n-1), 1) + np.diag([1.0]*(n-1), -1)
    yy = np.linalg.solve(A, -hh**2*np.pi**2*np.sin(np.pi*xs))
    err = np.max(abs(yy - np.sin(np.pi*xs)))
    print(f"Ex 1.32 N={N}: err={err:.4e}", f"order={np.log2(prev/err):.3f}" if prev else "")
    prev = err
print("Ex 1.33 trapezoidal factor at h=0.05:", (1 - 1.25)/(1 + 1.25))
# 1.34 cubic collocation, 5 points
xc = np.linspace(0, 1, 5)
M = np.column_stack([1 + xc, 2*xc + xc**2, 3*xc**2 + xc**3])
abc = np.linalg.lstsq(M, -np.ones(5), rcond=None)[0]
tt = np.linspace(0, 1, 1001)
yc = 1 + abc[0]*tt + abc[1]*tt**2 + abc[2]*tt**3
print("Ex 1.34 a,b,c =", abc, " y(1) =", 1 + abc.sum(), " max err",
      np.max(abs(yc - np.exp(-tt))))
# 1.35 Runge
runge = lambda x: 1/(1 + 25*x**2); xx = np.linspace(-1, 1, 20001)
for n in [5, 10, 15, 20]:
    xe = np.linspace(-1, 1, n + 1)
    xc = np.cos((2*np.arange(n + 1) + 1)*np.pi/(2*(n + 1)))
    ee = np.max(abs(np.polyval(np.polyfit(xe, runge(xe), n), xx) - runge(xx)))
    ec = np.max(abs(np.polyval(np.polyfit(xc, runge(xc), n), xx) - runge(xx)))
    print(f"Ex 1.35 n={n}: equispaced {ee:.4e}, Chebyshev {ec:.4e}")
fx = lambda x, y: x + y
y1 = solve(heun_step, fx, 0, 1.0, 0.1, 10)[1][-1]
y2 = solve(heun_step, fx, 0, 1.0, 0.05, 20)[1][-1]
R = (4*y2 - y1)/3
print("Ex 1.36 Heun h=.1,.05:", y1, y2, " Richardson", R, " error",
      abs(R - (2*E - 2)))
