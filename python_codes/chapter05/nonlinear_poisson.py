# Program 5.14: a quasilinear elliptic problem,
#   -div((1 + u^2) grad u) = f  in (0,1)^2,  u = 0 on the boundary,
# with f chosen so that u = sin(pi x) sin(pi y).  Hard-constraint PINN
# against finite differences with Picard iteration (a linear
# variable-coefficient problem per iteration).
import math, numpy as np, torch
import scipy.sparse as sp, scipy.sparse.linalg as spla
from pde_pinn import mlp, grid, sobol, D, lap, train, max_error

pi = math.pi
def f_np(x, y):
    u = np.sin(pi*x)*np.sin(pi*y)
    g2 = pi**2*(np.cos(pi*x)**2*np.sin(pi*y)**2 + np.sin(pi*x)**2*np.cos(pi*y)**2)
    return 2*pi**2*u*(1 + u*u) - 2*u*g2
f = lambda X: torch.tensor(f_np(X[:, :1].detach().numpy(), X[:, 1:].detach().numpy()))
exact = lambda X: torch.sin(pi*X[:, :1])*torch.sin(pi*X[:, 1:])
X = sobol(1024, [0, 0], [1, 1]); fX = f(X)
net = mlp(width=32, depth=3, seed=0)
u = lambda X: X[:, :1]*(1 - X[:, :1])*X[:, 1:]*(1 - X[:, 1:])*net(X)
def loss():
    U = u(X); a = 1 + U**2
    flux = sum(D(a*D(U, X, k), X, k) for k in range(2))
    return torch.mean((-flux - fX)**2)
h = train(net.parameters(), loss, adam=2000, lbfgs=1000)
print(f"PINN: final loss {h[-1]:.3e}, max error {max_error(u, exact, grid(101, interior=False)):.3e}, "
      f"{len(h)} loss evaluations")
print("FD + Picard:  h      iterations   max error")
for n in (15, 31, 63):
    hh = 1/(n + 1); x = np.linspace(0, 1, n + 2); Xg, Yg = np.meshgrid(x, x, indexing="ij")
    U = np.zeros_like(Xg); F = f_np(Xg, Yg)[1:-1, 1:-1].ravel(); idx = np.arange(n*n).reshape(n, n)
    for it in range(1, 101):
        a = 1 + U**2; rows, cols, vals = [], [], []
        for i in range(1, n + 1):
            for j in range(1, n + 1):
                k = idx[i - 1, j - 1]; s = 0.0
                for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    am = 0.5*(a[i, j] + a[i + di, j + dj]); s += am
                    if 1 <= i + di <= n and 1 <= j + dj <= n:
                        rows.append(k); cols.append(idx[i + di - 1, j + dj - 1]); vals.append(-am/hh**2)
                rows.append(k); cols.append(k); vals.append(s/hh**2)
        A = sp.csc_matrix((vals, (rows, cols)), shape=(n*n, n*n))
        Unew = np.zeros_like(U); Unew[1:-1, 1:-1] = spla.spsolve(A, F).reshape(n, n)
        change = np.abs(Unew - U).max(); U = Unew
        if change < 1e-12: break
    print(f"             1/{n + 1:<3d}     {it:3d}       {np.abs(U - np.sin(pi*Xg)*np.sin(pi*Yg)).max():.3e}")
