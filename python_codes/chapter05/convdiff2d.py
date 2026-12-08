# Program 5.x: a convection-dominated elliptic problem with a boundary layer,
#   -eps Laplace u + u_x = f in (0,1)^2,  u = 0 on the boundary,  eps = 0.01,
# exact u = w(x) sin(pi y), w = x - (e^{(x-1)/eps} - e^{-1/eps})/(1 - e^{-1/eps}).
# Hard-constraint PINN against central and upwind finite differences.
import math, numpy as np, torch
import scipy.sparse as sp, scipy.sparse.linalg as spla
from pde_pinn import mlp, grid, sobol, D, lap, train, max_error

pi, eps = math.pi, 0.01
w_np = lambda x: x - (np.exp((x - 1)/eps) - math.exp(-1/eps))/(1 - math.exp(-1/eps))
w = lambda x: x - (torch.exp((x - 1)/eps) - math.exp(-1/eps))/(1 - math.exp(-1/eps))
exact = lambda X: w(X[:, :1])*torch.sin(pi*X[:, 1:])
f = lambda X: (1 + eps*pi**2*w(X[:, :1]))*torch.sin(pi*X[:, 1:])
f_np = lambda x, y: (1 + eps*pi**2*w_np(x))*np.sin(pi*y)
X = sobol(2048, [0, 0], [1, 1]); Xt = grid(201, interior=False)
net = mlp(width=32, depth=3, seed=0)
u = lambda X: X[:, :1]*(1 - X[:, :1])*X[:, 1:]*(1 - X[:, 1:])*net(X)
h = train(net.parameters(), lambda: torch.mean((-eps*lap(u(X), X) + D(u(X), X, 0) - f(X))**2),
          adam=2000, lbfgs=1000)
with torch.no_grad():
    E = (u(Xt) - exact(Xt)).abs().ravel(); xt = Xt[:, 0].detach()
print(f"PINN: final loss {h[-1]:.3e}, max error {E.max().item():.3e}, "
      f"max error for x < 0.9: {E[xt < 0.9].max().item():.3e}")
print("finite differences:  h      scheme    cell Peclet   max error   max error for x < 0.9")
for n in (32, 64, 128):
    hh = 1/n; x = np.linspace(0, 1, n + 1)[1:-1]; Xg, Yg = np.meshgrid(x, x, indexing="ij")
    I = sp.eye(n - 1); T2 = sp.diags([-1.0, 2.0, -1.0], [-1, 0, 1], (n - 1, n - 1))/hh**2
    for scheme in ("central", "upwind"):
        if scheme == "central": Dx = sp.diags([-1.0, 1.0], [-1, 1], (n - 1, n - 1))/(2*hh)
        else: Dx = sp.diags([-1.0, 1.0], [-1, 0], (n - 1, n - 1))/hh
        A = eps*(sp.kron(T2, I) + sp.kron(I, T2)) + sp.kron(Dx, I)
        U = spla.spsolve(A.tocsc(), f_np(Xg, Yg).ravel()).reshape(n - 1, n - 1)
        Er = np.abs(U - w_np(Xg)*np.sin(pi*Yg))
        print(f"                   1/{n:<4d}  {scheme:8s}   {hh/(2*eps):6.3f}      {Er.max():.3e}   {Er[Xg < 0.9].max():.3e}")
