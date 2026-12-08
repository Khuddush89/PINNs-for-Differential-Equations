# Program 5.x: collocation points and the generalisation gap.  The
# hard-constraint Poisson PINN of Program 5.3 trained on N = 64, 256, 1024
# points from a uniform grid, from uniform random sampling and from a
# scrambled Sobol sequence.  "test residual" is the mean square residual
# on a 201 x 201 grid, i.e. (almost) the integral the loss approximates.
import math, numpy as np, torch
from pde_pinn import mlp, grid, sobol, lap, train, max_error

pi = math.pi
f = lambda X: 2*pi**2*torch.sin(pi*X[:, :1])*torch.sin(pi*X[:, 1:])
exact = lambda X: torch.sin(pi*X[:, :1])*torch.sin(pi*X[:, 1:]) + X[:, :1]*X[:, 1:]
phi = lambda X: X[:, :1]*(1 - X[:, :1])*X[:, 1:]*(1 - X[:, 1:])
Xt = grid(101, interior=False); Xf = grid(201, interior=False)
print("points  sampling   training loss   test residual   max error")
for n in (64, 256, 1024):
    m = int(round(math.sqrt(n)))
    sets = {"grid": grid(m), "random": torch.rand(n, 2, generator=torch.Generator().manual_seed(0),
                                                  dtype=torch.float64).requires_grad_(True),
            "Sobol": sobol(n, [0, 0], [1, 1])}
    for name, X in sets.items():
        net = mlp(width=32, depth=3, seed=0); u = lambda X, net=net: X[:, :1]*X[:, 1:] + phi(X)*net(X)
        h = train(net.parameters(), lambda: torch.mean((-lap(u(X), X) - f(X))**2), adam=2000, lbfgs=1000)
        rt = torch.mean((-lap(u(Xf), Xf) - f(Xf))**2).item()
        print(f" {n:5d}  {name:7s}     {h[-1]:.3e}       {rt:.3e}      {max_error(u, exact, Xt):.3e}")
