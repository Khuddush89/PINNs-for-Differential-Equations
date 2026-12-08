# Numerical answers for the Chapter 6 exercises (solutions manual).
import math, numpy as np, mpmath
from scipy.special import erfc, lambertw
from scipy.optimize import brentq
from frac_lib import ml, gl_weights
G = math.gamma
print("A1  Gamma(1/2), Gamma(3/2), Gamma(5/2), B(1/2,1/2):",
      f"{G(.5):.6f} {G(1.5):.6f} {G(2.5):.6f} {G(.5)**2/G(1):.6f}")
print(f"A2  I^0.5 t^2 = 2 t^2.5/Gamma(3.5) = {2/G(3.5):.6f} t^2.5, I^1.5 t^2 = {2/G(4.5):.6f} t^3.5")
print(f"A3  RL D^0.5 of 1 at t = 1: 1/Gamma(0.5) = {1/G(.5):.6f}")
print(f"A4  D^0.5 t^2 = 2/Gamma(2.5) t^1.5 = {2/G(2.5):.6f} t^1.5")
print(f"A5  E_1/2(-0.5) = e^0.25 erfc(0.5) = {math.exp(.25):.6f} x {erfc(.5):.6f} = {math.exp(.25)*erfc(.5):.6f};"
      f" series {ml(.5, np.array([-.5]))[0]:.6f}")
b = [(j + 1)**0.75 - j**0.75 for j in range(4)]
print("A6  L1 weights b_j, alpha = 0.25:", " ".join(f"{v:.6f}" for v in b))
print("A7  GL weights, alpha = 0.5:", " ".join(f"{v:.7f}" for v in gl_weights(.5, 4)))
f2 = lambda t: t**2/2 - 2*t + 1.5
print(f"A8  y(1) = 0, y(1.5) = {f2(1.5):.6f}, y(2) = {f2(2.0):.6f}")
print(f"A9  b = 0.1: lambda = W0(-0.1) = {lambertw(-0.1).real:.6f}, check {(-0.1*math.exp(-lambertw(-0.1).real)):.6f}")
print(f"A10 y = cos t, y(1) = {math.cos(1):.6f}")
q = 0.5; c = [1.0]
for k in range(4): c.append(q**k*c[-1]/(k + 1))
print("A11 pantograph a = 0, b = 1, q = 1/2: c_0..c_4 =", " ".join(f"{v:.7f}" for v in c))
print(f"A12 GL at t_1 for u = t: relative error 1 - Gamma(1.5) = {1 - G(1.5):.6f}")
x0, x1 = math.log(1e-10)/0.5, math.log(40/1e-3)
print(f"A13 x0 = {x0:.6f}, x1 = {x1:.6f}, length {x1 - x0:.6f}, terms {len(np.arange(x0, x1 + 0.25, 0.5))}")
print("A14 y = f + lam c x, c = int s f + lam c/3: eigenvalue lam = 3")
print(f"B2  alpha = 1.5, u = 1 + t, t = 1: RL = 1/Gamma(-0.5) + 1/Gamma(0.5) = {1/G(-.5):.6f} + {1/G(.5):.6f}"
      f" = {1/G(-.5) + 1/G(.5):.6f}")
with mpmath.workdps(40):
    e15 = mpmath.nsum(lambda k: (-1)**k/mpmath.gamma(1.5*k + 1), [0, mpmath.inf])
print(f"B3  E_1.5(-1) = {float(e15):.6f}")
print(f"B4  L1 at t_1 for t^2: ratio (2 - alpha)/2 = {1.5/2:.6f}")
with mpmath.workdps(80):
    z = -mpmath.mpf(10)**0.5
    e = mpmath.nsum(lambda k: z**k/mpmath.gamma(0.5*k + 1), [0, 400], method="direct")
print(f"B6  E_0.5(-10^0.5) = {float(e):.6f}, asymptotic 10^-0.5/Gamma(0.5) = {10**-.5/G(.5):.6f},"
      f" e^10 erfc(sqrt10) = {float(mpmath.exp(10)*mpmath.erfc(mpmath.sqrt(10))):.6f}")
print(f"B7  tau = 2: critical b = pi/4 = {math.pi/4:.6f}, period 4 tau = 8")
g = lambda l: math.e/2*math.exp(-l) + math.exp(l - 1)/2 - l
r2 = brentq(g, 1.5, 5); print(f"B8  real roots lambda = 1 (g = {g(1):.1e}) and {r2:.6f}; g'(1) = -1")
h = 0.1; S0 = h/2; y1 = (1 + h/2*(0 - S0))/(1 + h*h/4)
print(f"B9  y1 = {y1:.6f}, cos(0.1) = {math.cos(0.1):.6f}")
def panto(t, a=-1, b=0.5, q=0.5):
    with mpmath.workdps(80):
        c = [mpmath.mpf(1)]; s = mpmath.mpf(0)
        for k in range(600): c.append((a + b*mpmath.mpf(q)**k)*c[-1]/(k + 1))
        return float(sum(ck*mpmath.mpf(t)**k for k, ck in enumerate(c)))
print(f"B10 kappa = ln(2)/ln(0.5) = {math.log(2)/math.log(.5):.1f}; t y(t): t = 10 {10*panto(10):.6f},"
      f" 20 {20*panto(20):.6f}, 40 {40*panto(40):.6f}")
print(f"B11 lam(1 + lam) < 1 iff lam < {(math.sqrt(5) - 1)/2:.6f}; inclusion needs lam <= 0.5")
print(f"B12 one-point Gauss-Jacobi: node 2/3, weight 2; D^0.5 t^2 at 1 = 8/(3 sqrt(pi)) = {8/(3*math.sqrt(math.pi)):.6f}")
