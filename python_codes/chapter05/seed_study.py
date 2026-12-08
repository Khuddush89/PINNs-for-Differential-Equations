# Program 5.15: seed sensitivity.  The hard-constraint Poisson PINN of
# Program 5.3 (1024 points) and the Helmholtz-type problem of Program 5.4
# with a = 4 are trained with five different seeds (network initialisation
# only; collocation points and budget unchanged).
import math, torch
from pde_pinn import mlp, grid, sobol, lap, train, max_error

pi = math.pi
Xt = grid(101, interior=False); X = sobol(1024, [0, 0], [1, 1]); X2 = sobol(2048, [0, 0], [1, 1])
phi = lambda X: X[:, :1]*(1 - X[:, :1])*X[:, 1:]*(1 - X[:, 1:])
f1 = lambda X: 2*pi**2*torch.sin(pi*X[:, :1])*torch.sin(pi*X[:, 1:])
ex1 = lambda X: torch.sin(pi*X[:, :1])*torch.sin(pi*X[:, 1:]) + X[:, :1]*X[:, 1:]
ex4 = lambda X: torch.sin(4*pi*X[:, :1])*torch.sin(4*pi*X[:, 1:])
print("seed   Poisson (hard BC): loss, max error     a = 4: loss, max error")
res = {1: [], 4: []}
for seed in range(5):
    net = mlp(width=32, depth=3, seed=seed); u1 = lambda X, n=net: X[:, :1]*X[:, 1:] + phi(X)*n(X)
    h1 = train(net.parameters(), lambda: torch.mean((-lap(u1(X), X) - f1(X))**2), adam=2000, lbfgs=1000)
    net4 = mlp(width=32, depth=3, seed=seed); u4 = lambda X, n=net4: 16*phi(X)*n(X)
    h4 = train(net4.parameters(), lambda: torch.mean((-lap(u4(X2), X2) - 32*pi**2*ex4(X2))**2/(32*pi**2)**2),
               adam=2000, lbfgs=1000)
    e1, e4 = max_error(u1, ex1, Xt), max_error(u4, ex4, Xt); res[1].append(e1); res[4].append(e4)
    print(f"  {seed}         {h1[-1]:.3e}   {e1:.3e}            {h4[-1]:.3e}   {e4:.3e}")
for k, name in ((1, "Poisson"), (4, "a = 4")):
    r = sorted(res[k]); print(f"{name:8s}: smallest {r[0]:.3e}, median {r[2]:.3e}, largest {r[-1]:.3e}, "
                              f"ratio {r[-1]/r[0]:.1f}")
