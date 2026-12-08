# Program 4.18: the Prothero-Robinson equation u' = -lam (u - cos t) - sin t
# on [0, 2].  With u(0) = 1 the solution is cos t for every lam; with
# u(0) = 2 it is cos t + e^{-lam t}.  PINN error compared with the bound
# max|e| <= max|r| / lam of the one-sided Lipschitz bound, and with RK4
# and implicit Euler at fixed step.
import math, numpy as np, torch
from ode_pinn import mlp, points, d, train
from classical import rk4

t = points(0, 2, 201)
tt = torch.linspace(0, 2, 4001).reshape(-1, 1).requires_grad_(True)
print("u(0) = 1 (smooth solution cos t):")
print("    lam     final loss   max |r| (test)   max error   max|r|/lam")
for lam in (10.0, 1e3, 1e5):
    net = mlp(width=32, depth=2, seed=0)
    u = lambda s: 1 + s*net(s)
    r = lambda s: d(u(s), s) + lam*(u(s) - torch.cos(s)) + torch.sin(s)
    hist = train(net.parameters(), lambda: torch.mean(r(t)**2), adam=3000, lbfgs=1000)
    rmax = r(tt).abs().max().item()
    err = (u(tt) - torch.cos(tt)).abs().max().item()
    print(f"  {lam:7.0e}   {hist[-1]:.3e}    {rmax:.3e}       {err:.3e}   {rmax/lam:.3e}")
print("classical methods for lam = 1e5, u(0) = 1:")
f = lambda s, y: -1e5*(y - math.cos(s)) - math.sin(s)
for n in (50000, 80000):
    with np.errstate(all="ignore"):
        tg, Y = rk4(f, 0, 1.0, 2, n)
        e = np.abs(Y[:, 0] - np.cos(tg)).max()
    print(f"  RK4, {n} steps (h lam = {2/n*1e5:.1f}): max error "
          + (f"{e:.3e}" if np.isfinite(e) else "overflow (unstable)"))
for n in (20, 200):      # implicit Euler, solved exactly at each step
    h, y, e = 2/n, 1.0, 0.0
    for k in range(1, n + 1):
        y = (y + h*1e5*math.cos(k*h) - h*math.sin(k*h))/(1 + h*1e5)
        e = max(e, abs(y - math.cos(k*h)))
    print(f"  implicit Euler, {n} steps (h = {h:.2f}): max error {e:.3e}")
print("u(0) = 2, lam = 1000 (initial layer e^{-1000 t}):")
for name, phi in (("t", lambda s: s), ("1-exp(-1000t)", lambda s: 1 - torch.exp(-1000*s))):
    net = mlp(width=32, depth=2, seed=0)
    u = lambda s: 2 + phi(s)*net(s)
    r = lambda s: d(u(s), s) + 1e3*(u(s) - torch.cos(s)) + torch.sin(s)
    hist = train(net.parameters(), lambda: torch.mean(r(t)**2), adam=3000, lbfgs=1000)
    err = (u(tt) - torch.cos(tt) - torch.exp(-1e3*tt)).abs().max().item()
    print(f"  trial factor {name:14s}: final loss {hist[-1]:.3e}, max error {err:.3e}")
