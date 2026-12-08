# Program 6.11: stability of y'(t) = -b y(t - tau).  The characteristic
# equation lambda = -b e^{-lambda tau} has the roots lambda = W_k(-b tau)/tau
# (branches W_k of the Lambert W function); the rightmost root comes from
# the principal branch k = 0.  Stability holds iff b tau < pi/2.
import math, numpy as np
from scipy.special import lambertw
from dde_lib import rk4_dde

tau = 1.0
print("   b      rightmost root lambda_0          |y| on [19, 20] (RK4, h = 0.01)")
for b in (0.2, 0.35, 1.0, 1.5, math.pi/2, 1.7):
    lam = lambertw(-b*tau, 0)/tau
    t, y, _ = rk4_dde(lambda s, y, z: -b*z, lambda s: np.ones_like(s), tau, 20.0, 0.01)
    print(f" {b:.4f}   {lam.real:+.6f} {lam.imag:+.6f}i      {np.abs(y[t >= 19]).max():.3e}")
print("roots for b = 1 on the branches k = 0, 1, 2:")
print("   ", ", ".join(f"{(lambertw(-1.0, k)).real:+.4f}{(lambertw(-1.0, k)).imag:+.4f}i" for k in (0, 1, 2)))
