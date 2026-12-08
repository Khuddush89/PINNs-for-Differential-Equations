# Program 4.10: the linear BVP -u'' + u = f on [0, 1] with exact solution
# u = sin(pi x) + x.  (a) Dirichlet conditions u(0) = 0, u(1) = 1, hard;
# (b) Robin condition u'(0) - u(0) = pi + 1 (soft) and u(1) = 1 (hard).
# Compared with second-order finite differences.
import math, numpy as np, torch
from ode_pinn import mlp, points, d, train, max_error
from classical import fd_bvp

pi = math.pi
exact = lambda x: torch.sin(pi*x) + x
f = lambda x: (pi**2 + 1)*torch.sin(pi*x) + x
x = points(0, 1, 51); x0 = torch.zeros(1, 1, requires_grad=True)
res = lambda u: -d(d(u(x), x), x) + u(x) - f(x)

net = mlp(width=32, depth=2, seed=0)
ua = lambda s: s + s*(1 - s)*net(s)
hist = train(net.parameters(), lambda: torch.mean(res(ua)**2), adam=3000, lbfgs=1000)
print(f"(a) Dirichlet, hard: final loss {hist[-1]:.3e}, max error {max_error(ua, exact, 0, 1):.3e}")

net_b = mlp(width=32, depth=2, seed=0)
ub = lambda s: s + (1 - s)*net_b(s)                     # only u(1) = 1 is built in
robin = lambda: (d(ub(x0), x0) - ub(x0) - (pi + 1))**2
hist = train(net_b.parameters(), lambda: torch.mean(res(ub)**2) + robin().sum(),
             adam=3000, lbfgs=1000)
print(f"(b) Robin, soft:     final loss {hist[-1]:.3e}, max error {max_error(ub, exact, 0, 1):.3e}")

print("finite differences for (a):")
print("    n      h        max error   ratio")
prev = None
for n in (10, 20, 40, 80, 160):
    xs, U = fd_bvp(lambda s: 0*s, lambda s: 1 + 0*s,
                   lambda s: (pi**2 + 1)*np.sin(pi*s) + s, 0, 1, 0, 1, n)
    e = np.abs(U - np.sin(pi*xs) - xs).max()
    print(f"  {n:4d}  {1/n:.5f}   {e:.3e}   {'' if prev is None else f'{prev/e:.2f}'}")
    prev = e
xx = torch.linspace(0, 1, 401).reshape(-1, 1)
with torch.no_grad():
    np.savez("../../numerical_results/chapter04/bvp_linear_data.npz", x=xx.numpy().ravel(),
             ea=(ua(xx) - exact(xx)).numpy().ravel(), eb=(ub(xx) - exact(xx)).numpy().ravel())
