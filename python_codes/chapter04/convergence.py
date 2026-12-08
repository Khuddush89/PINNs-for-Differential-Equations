# Program 4.20: convergence of classical methods against the behaviour of
# PINNs.  Euler and RK4 for u' = -u on [0, 1]; shooting (RK4 + secant)
# for -u'' + u = (pi^2 + 1) sin(pi x) + x, u(0) = 0, u(1) = 1; and hard-
# constrained PINNs for u' = -u of increasing width (same training budget).
import math, numpy as np, torch
from classical import euler, rk4, shoot
from ode_pinn import mlp, points, d, train, max_error

f = lambda t, y: -y
print("u' = -u:   n      Euler error  order    RK4 error    order")
pe = pr = None
for n in (10, 20, 40, 80, 160):
    ee = abs(euler(f, 0, 1.0, 1, n)[1][-1, 0] - math.exp(-1))
    er = abs(rk4(f, 0, 1.0, 1, n)[1][-1, 0] - math.exp(-1))
    oe = "" if pe is None else f"{math.log2(pe/ee):.2f}"
    orr = "" if pr is None else f"{math.log2(pr/er):.2f}"
    print(f"          {n:4d}    {ee:.3e}   {oe:5s}   {er:.3e}   {orr}")
    pe, pr = ee, er
print("shooting for -u'' + u = f:  n    max error    order")
prev = None
F = lambda x, u, v: u - (math.pi**2 + 1)*math.sin(math.pi*x) - x
for n in (5, 10, 20, 40):
    x, U, s, it = shoot(F, 0, 1, 0, 1, 0.0, 1.0, n=n)
    e = np.abs(U - np.sin(math.pi*x) - x).max()
    order = "" if prev is None else f"{math.log2(prev/e):.2f}"
    print(f"                           {n:3d}   {e:.3e}    {order}")
    prev = e
print("PINN for u' = -u (hard IC, 32 points, Adam 3000 + L-BFGS 500):")
print("   width   parameters   final loss    max error")
t = points(0, 1, 32)
for width in (5, 10, 20, 40, 80):
    net = mlp(width=width, depth=2, seed=0)
    u = lambda s: 1 + s*net(s)
    hist = train(net.parameters(), lambda: torch.mean((d(u(t), t) + u(t))**2),
                 adam=3000, lbfgs=500)
    P = sum(p.numel() for p in net.parameters())
    e = max_error(u, lambda s: torch.exp(-s), 0, 1)
    print(f"   {width:4d}     {P:6d}      {hist[-1]:.3e}     {e:.3e}")
