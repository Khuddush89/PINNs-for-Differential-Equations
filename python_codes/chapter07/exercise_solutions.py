# Numerical answers for the Chapter 7 exercises (solutions manual).
import math, numpy as np
from numpy.polynomial import legendre as L
e = math.exp
print(f"A1  y = exp(-0.5 t): best time 2, |dy/dk| = 2/e = {2*e(-1):.6f}, s.e. = {1/(2*e(-1)):.6f} sigma")
J = np.array([[1, 1], [1, 1.001]]); s = np.linalg.svd(J, compute_uv=False)
print(f"A3  singular values {s[0]:.6f} {s[1]:.6e}, condition number {s[0]/s[1]:.1f}")
A, y, a = 0.01, 1.001, 1e-4
print(f"A4  x_alpha = {A*y/(A*A + a):.4f}, unregularised {y/A:.4f}")
r = np.array([2, 2, 4, 0.0]); p1 = r/r.mean() + 1; p2 = r**2
print("A5  k = c = 1:", " ".join(f"{v:.4f}" for v in p1/p1.sum()), "; k = 2, c = 0:", " ".join(f"{v:.6f}" for v in p2/p2.sum()))
print(f"A6  L_r = (2 pi)^4/2 = {(2*math.pi)**4/2:.4f}, L_b = 1")
print(f"A7  lam_hat = {50/0.2:.1f}, new lam = {0.9*10 + 0.1*250:.1f}")
print(f"A8  flux jump 0.8, cPINN term 0.64 mu")
x = np.linspace(-1, 1, 200001); P = lambda k: L.legval(x, [0]*k + [1])
phi2 = P(3) - P(1); dphi2 = np.gradient(phi2, x)
print(f"A9  int (phi_2')^2 = {np.trapezoid(dphi2**2, x):.4f} (exact 10)")
print(f"A10 c_1 = {np.trapezoid(P(2) - P(0), x)/6:.6f}")
k, kap = 0.05, 2.0
print(f"A12 implicit Euler dy1/dkappa = {-k/(1 + kap*k)**2:.7f}, exact {-k*e(-kap*k):.7f}")
print(f"A13 DeepONet parameters {100*50 + 50 + 2*(50*50 + 50) + 50 + 50 + 2*(50*50 + 50) + 1}")
spec, byp = 32*32*16, 32*32 + 32; tot = 4*(spec + byp) + 2*32 + 32 + 32*128 + 128 + 128 + 1
print(f"A14 FNO parameters (torch count) {tot}, real numbers {tot + 4*spec}")
R0, S0 = 3.0, 0.99
print(f"A15 I_max = {S0 + 0.01 - (1 + math.log(R0*S0))/R0:.6f}, at S = {1/R0:.6f}")
print(f"A16 w_max = 5 q/(384 EI) = {5*2/(384*5):.6f}")
print(f"A17 bound factor L^2/8 = 0.5, error bound {0.5*0.01:.4f}")
# B1: sensitivities of the oscillator at the 40 sample times, sigma = 0.01
c0, k0 = 0.4, 4.0; td = np.linspace(0, 6, 40)
def yex(t, c, kk):
    w = np.sqrt(kk - c*c/4); return np.exp(-c*t/2)*(np.cos(w*t) + c/(2*w)*np.sin(w*t))
hh = 1e-6
Jo = np.stack([(yex(td, c0 + hh, k0) - yex(td, c0 - hh, k0))/(2*hh), (yex(td, c0, k0 + hh) - yex(td, c0, k0 - hh))/(2*hh)], 1)
C = 0.01**2*np.linalg.inv(Jo.T @ Jo); sv = np.linalg.svd(Jo, compute_uv=False)
print(f"B1  singular values of J: {sv[0]:.4f} {sv[1]:.4f}; s.e. (sigma = 0.01): c {np.sqrt(C[0,0]):.2e}, k {np.sqrt(C[1,1]):.2e}")
for lam in (1, 10, 100):
    th = 2/(1 + lam); print(f"B4  lam = {lam:3d}: theta = {th:.6f}, L_b = {th*th:.6f} <= 4/lam = {4/lam:.4f}")
xg = np.linspace(-1, 1, 200001)
m11 = np.trapezoid((L.legval(xg, [0, 0, 1]) - 1)**2, xg); m13 = np.trapezoid((L.legval(xg, [0, 0, 1]) - 1)*(L.legval(xg, [0, 0, 0, 0, 1]) - L.legval(xg, [0, 0, 1])), xg)
print(f"B6  int phi_1^2 = {m11:.4f}, int phi_1 phi_3 = {m13:.4f}")
xh = 2*math.tanh(0.05)
print(f"B7  CN estimate kappa = {xh/0.1:.7f}, bias {xh/0.1 - 1:.3e}, -(kappa k)^2/12 = {-(0.1)**2/12:.3e}")
fp = lambda yy: -0.5 + 3*yy/(1 + yy*yy)**2
for yy in ((3 - 5**0.5)/2, (3 + 5**0.5)/2): print(f"B8  y* = {yy:.6f}, f'(y*) = {fp(yy):.6f}")
print(f"B8  f'(0) = -0.5")
bet = (math.log(2)/3 + 0.25)/0.99
print(f"B11 r = ln2/3 = {math.log(2)/3:.6f}, beta = {bet:.6f}, R0 = {bet/0.25:.4f}")
print(f"B12 break-even N = {3600/(2 - 0.01):.2f}")
