# Program 5.x: the heat equation in two space dimensions,
#   u_t = Laplace u on (0,1)^2 x (0, 0.1],  u = 0 on the boundary,
#   u(x,y,0) = sin(pi x) sin(pi y) + sin(2 pi x) sin(pi y)
# (exact: e^{-2 pi^2 t} sin(pi x) sin(pi y) + e^{-5 pi^2 t} sin(2 pi x) sin(pi y)).
# Hard-constraint PINN with output scaling against Crank-Nicolson with the
# five-point Laplacian (sparse LU factorisation computed once).
import math, numpy as np, torch
import scipy.sparse as sp, scipy.sparse.linalg as spla
from pde_pinn import mlp, sobol, D, lap, train

pi, T = math.pi, 0.1
def ex_np(x, y, t):
    return np.exp(-2*pi**2*t)*np.sin(pi*x)*np.sin(pi*y) + np.exp(-5*pi**2*t)*np.sin(2*pi*x)*np.sin(pi*y)
u0 = lambda X: torch.sin(pi*X[:, :1])*torch.sin(pi*X[:, 1:2])*(1 + 2*torch.cos(pi*X[:, :1]))
X = sobol(4096, [0, 0, 0], [1, 1, T])
net = mlp(n_in=3, width=32, depth=3, seed=0)
bub = lambda X: X[:, :1]*(1 - X[:, :1])*X[:, 1:2]*(1 - X[:, 1:2])
u = lambda X: u0(X) + 10*(1 - torch.exp(-5*pi**2*X[:, 2:]))*bub(X) \
    *net(torch.cat([X[:, :2], X[:, 2:]/T], 1))
h = train(net.parameters(), lambda: torch.mean((D(u(X), X, 2) - lap(u(X), X, dims=[0, 1]))**2),
          adam=3000, lbfgs=1500)
g = np.linspace(0, 1, 51); GX, GY = np.meshgrid(g, g, indexing="ij")
err = 0.0
for tv in np.linspace(0, T, 11):
    G = torch.tensor(np.stack([GX.ravel(), GY.ravel(), tv + 0*GX.ravel()], 1))
    with torch.no_grad(): err = max(err, np.abs(u(G).numpy().ravel() - ex_np(GX.ravel(), GY.ravel(), tv)).max())
print(f"PINN: final loss {h[-1]:.3e}, {len(h)} loss evaluations, max error on [0,1]^2 x [0,0.1] {err:.3e}")
print("Crank-Nicolson:  h      k       unknowns   steps   max error at t = 0.1")
for n, m in ((16, 10), (32, 20), (64, 40)):
    hh = 1/n; k = T/m; x = np.linspace(0, 1, n + 1)[1:-1]; Xg, Yg = np.meshgrid(x, x, indexing="ij")
    T1 = sp.diags([1.0, -2.0, 1.0], [-1, 0, 1], (n - 1, n - 1)); I = sp.eye(n - 1)
    L = (sp.kron(T1, I) + sp.kron(I, T1))/hh**2; A = sp.eye((n - 1)**2) - k/2*L; B = sp.eye((n - 1)**2) + k/2*L
    lu = spla.splu(A.tocsc()); U = ex_np(Xg, Yg, 0).ravel()
    for _ in range(m): U = lu.solve(B@U)
    print(f"              1/{n:<3d}   {k:.4f}    {(n - 1)**2:5d}     {m:3d}     {np.abs(U - ex_np(Xg, Yg, T).ravel()).max():.3e}")
