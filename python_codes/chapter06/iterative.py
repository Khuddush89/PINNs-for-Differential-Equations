# Program 6.18: iterative differential equations y'(x) = f(x, y(y(x))) on [0, 1].
#  (A) y' = ((1 - 2w)/(1 - w))^2, w = y(y(x)), y(0) = 0; exact y = x/(1 + x),
#      a lagging problem (y(x) <= x);
#  (B) y' = w/4 + g(x), w = y(y(x)), y(0) = 1/2, with g chosen so that
#      y = 1/2 + sin(2x)/8; here y(x) > x for x < 0.618, so the equation
#      cannot be solved by marching in x.
# Picard iteration on a grid (trapezoidal rule, linear interpolation; for (A) started
# from y = x/2, since the start y = 0 gives y = x and then w = 1 at x = 1) against PINNs.
import math, numpy as np, torch
from frac_lib import mlp, train, d

ya = lambda x: x/(1 + x); fa = lambda x, w: ((1 - 2*w)/(1 - w))**2
yb = lambda x: 0.5 + np.sin(2*x)/8
gb = lambda x: np.cos(2*x)/4 - yb(yb(x))/4; fb = lambda x, w: w/4 + gb(x)
xs = np.linspace(0, 1, 2001); w = np.linspace(0, 1, 201)
M = max(abs(fb(x, ww)) for x in xs[::50] for ww in w)          # max over a 41 x 201 grid
print(f"(B): y(x) = x at x = {xs[np.argmax(yb(xs) < xs)]:.4f}; L = 1/4, M = max|f| = {M:.4f}, L(1 + M) = {0.25*(1 + M):.4f},")
print(f"     "
      f"[y0 - M, y0 + M] = [{0.5 - M:.4f}, {0.5 + M:.4f}] lies in [0, 1]")
def picard(f, y0, N, tol=1e-13, start=lambda x: 0*x):
    x = np.linspace(0, 1, N + 1); y = y0 + start(x)
    for it in range(1, 200):
        F = f(x, np.interp(np.interp(x, x, y), x, y))
        yn = y0 + np.concatenate([[0], np.cumsum((F[1:] + F[:-1])/2)/N])
        dif = np.abs(yn - y).max(); y = yn
        if dif < tol: return x, y, it
    return x, y, it
print("Picard + trapezoid:   N     (A) max error  iterations   (B) max error  iterations")
for N in (50, 100, 200, 400):
    xa, Ya, ia = picard(fa, 0.0, N, start=lambda x: x/2); xb, Yb, ib = picard(fb, 0.5, N)
    print(f"                   {N:4d}      {np.abs(Ya - ya(xa)).max():.3e}      {ia:3d}"
          f"         {np.abs(Yb - yb(xb)).max():.3e}      {ib:3d}")
xc = torch.linspace(0, 1, 101)[1:].reshape(-1, 1); xt = torch.linspace(0, 1, 201).reshape(-1, 1)
for name, y0, ft, ye in (("(A)", 0.0, lambda x, w: ((1 - 2*w)/(1 - w))**2, ya),
                         ("(B)", 0.5, lambda x, w: w/4 + torch.cos(2*x)/4
                          - (0.5 + torch.sin(2*(0.5 + torch.sin(2*x)/8))/8)/4, yb)):
    net = mlp(seed=0); u = lambda s: y0 + s*net(s)
    def loss():
        x = xc.clone().requires_grad_(True); U = u(x)
        return torch.mean((d(U, x) - ft(x, u(U)))**2)
    h = train(net.parameters(), loss)
    with torch.no_grad(): E = (u(xt) - torch.tensor(ye(xt.numpy()))).abs().max().item()
    print(f"PINN {name}: final loss {h[-1]:.3e}, max error {E:.3e}")
