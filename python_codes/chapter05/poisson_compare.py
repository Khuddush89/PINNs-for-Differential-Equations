# Program 5.3: the Poisson problem -Laplace u = 2 pi^2 sin(pi x) sin(pi y)
# on the unit square with u = xy on the boundary (exact solution
# u = sin(pi x) sin(pi y) + xy).  PINNs with soft and with hard boundary
# conditions, for two numbers of collocation points, against the
# five-point finite-difference method on three grids.
import math, numpy as np, torch
from pde_pinn import mlp, grid, sobol, lap, train, max_error, rel_l2
from fd_pde import poisson5

pi = math.pi
f = lambda X: 2*pi**2*torch.sin(pi*X[:, :1])*torch.sin(pi*X[:, 1:])
exact = lambda X: torch.sin(pi*X[:, :1])*torch.sin(pi*X[:, 1:]) + X[:, :1]*X[:, 1:]
Xt = grid(101, interior=False)
s = torch.linspace(0, 1, 65)[:-1]; z, o = torch.zeros(64), torch.ones(64)
Xb = torch.cat([torch.stack(p, 1) for p in ((s, z), (o, s), (1 - s, o), (z, 1 - s))])
gb = Xb[:, :1]*Xb[:, 1:]                       # boundary values u = xy
out = {}
print("method                points   final loss   max error    rel. L2     evaluations")
for n in (256, 1024):
    X = sobol(n, [0, 0], [1, 1])
    for mode in ("soft", "hard"):
        net = mlp(width=32, depth=3, seed=0)
        if mode == "soft":
            u = net
            loss = lambda: torch.mean((-lap(u(X), X) - f(X))**2) + torch.mean((u(Xb) - gb)**2)
        else:
            phi = lambda X: X[:, :1]*(1 - X[:, :1])*X[:, 1:]*(1 - X[:, 1:])
            u = lambda X, net=net: X[:, :1]*X[:, 1:] + phi(X)*net(X)
            loss = lambda: torch.mean((-lap(u(X), X) - f(X))**2)
        h = train(net.parameters(), loss, adam=2000, lbfgs=1000)
        print(f"PINN, {mode} BC       {n:5d}    {h[-1]:.3e}    "
              f"{max_error(u, exact, Xt):.3e}    {rel_l2(u, exact, Xt):.3e}    {len(h)}")
        if n == 1024:
            with torch.no_grad(): out[mode] = (u(Xt) - exact(Xt)).numpy().reshape(101, 101)
            if mode == "hard":   # a posteriori bound max|r|/8 (maximum principle)
                Xf = grid(201, interior=False); rf = (-lap(u(Xf), Xf) - f(Xf)).abs().max().item()
                bound = rf/8
for n in (15, 31, 63):
    Xg, Yg, U = poisson5(lambda x, y: 2*pi**2*np.sin(pi*x)*np.sin(pi*y), lambda x, y: x*y, n)
    E = U - np.sin(pi*Xg)*np.sin(pi*Yg) - Xg*Yg
    print(f"five-point FD, h = 1/{n + 1:<2d} {n*n:5d}        -       {np.abs(E).max():.3e}")
print(f"hard PINN (1024 points): max |r| on a 201 x 201 grid {8*bound:.3e}, bound max|r|/8 = {bound:.3e}")
np.savez("../../numerical_results/chapter05/poisson_compare_data.npz", **out)
