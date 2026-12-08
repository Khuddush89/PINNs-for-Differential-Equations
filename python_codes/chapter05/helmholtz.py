# Program 5.4: spectral bias in two dimensions.  -Laplace u = f on the unit
# square, u = 0 on the boundary, with the exact solution
# u = sin(a pi x) sin(a pi y) for a = 1, 2, 4, 8.  The same hard-constraint
# PINN and budget for every a, against the five-point method with h = 1/64.
import math, numpy as np, torch
from pde_pinn import mlp, grid, sobol, lap, train, max_error, rel_l2
from fd_pde import poisson5

pi = math.pi
X = sobol(2048, [0, 0], [1, 1]); Xt = grid(101, interior=False)
phi = lambda X: X[:, :1]*(1 - X[:, :1])*X[:, 1:]*(1 - X[:, 1:])
print("  a    final loss    PINN rel. L2   PINN max err   FD max err (h = 1/64)")
for a in (1, 2, 4, 8):
    ex = lambda X: torch.sin(a*pi*X[:, :1])*torch.sin(a*pi*X[:, 1:])
    f = lambda X: 2*(a*pi)**2*ex(X)
    net = mlp(width=32, depth=3, seed=0); u = lambda X: 16*phi(X)*net(X)
    h = train(net.parameters(), lambda: torch.mean((-lap(u(X), X) - f(X))**2/(2*(a*pi)**2)**2),
              adam=2000, lbfgs=1000)
    Xg, Yg, U = poisson5(lambda x, y: 2*(a*pi)**2*np.sin(a*pi*x)*np.sin(a*pi*y),
                         lambda x, y: 0*x, 63)
    efd = np.abs(U - np.sin(a*pi*Xg)*np.sin(a*pi*Yg)).max()
    print(f"  {a}    {h[-1]:.3e}     {rel_l2(u, ex, Xt):.3e}      {max_error(u, ex, Xt):.3e}"
          f"      {efd:.3e}")
