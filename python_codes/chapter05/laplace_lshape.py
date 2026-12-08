# Program 5.9: the Laplace equation on the L-shaped domain
# (-1,1)^2 minus [0,1) x (-1,0] with the singular exact solution
# u = r^{2/3} sin(2 theta/3) (theta in [0, 3 pi/2]) as Dirichlet data.
# PINN with soft boundary conditions against the five-point method.
import math, numpy as np, torch
import scipy.sparse as sp, scipy.sparse.linalg as spla
from pde_pinn import mlp, sobol, lap, train

def exact_np(x, y):
    th = np.mod(np.arctan2(y, x), 2*np.pi); return np.hypot(x, y)**(2/3)*np.sin(2*th/3)
def exact(X):
    x, y = X[:, :1], X[:, 1:]
    th = torch.remainder(torch.atan2(y, x), 2*math.pi)
    return torch.sqrt(x*x + y*y)**(2/3)*torch.sin(2*th/3)
inside = lambda x, y: ~((x >= 0) & (y <= 0))
P = sobol(2730, [-1, -1], [1, 1]).detach(); P = P[inside(P[:, 0], P[:, 1])]
X = P.clone().requires_grad_(True)
s = torch.linspace(0, 1, 41)[:-1]
segs = [((0, 0), (1, 0)), ((1, 0), (1, 1)), ((1, 1), (-1, 1)), ((-1, 1), (-1, -1)),
        ((-1, -1), (0, -1)), ((0, -1), (0, 0))]
Xb = torch.cat([torch.stack([a[0] + (b[0] - a[0])*s, a[1] + (b[1] - a[1])*s], 1) for a, b in segs])
gb = exact(Xb)
net = mlp(width=32, depth=3, seed=0)
h = train(net.parameters(), lambda: torch.mean(lap(net(X), X)**2) + torch.mean((net(Xb) - gb)**2),
          adam=2000, lbfgs=1000)
g = np.linspace(-1, 1, 201); GX, GY = np.meshgrid(g, g, indexing="ij"); m = inside(GX, GY)
Gt = torch.tensor(np.stack([GX[m], GY[m]], 1))
with torch.no_grad(): E = np.abs(net(Gt).numpy().ravel() - exact_np(GX[m], GY[m]))
r = np.hypot(GX[m], GY[m])
print(f"PINN ({X.shape[0]} points): final loss {h[-1]:.3e}, max error {E.max():.3e},")
print(f"      max error for r > 0.25: {E[r > 0.25].max():.3e}")
print("five-point FD:  h       unknowns   max error   max error for r > 0.25")
for n in (16, 32, 64, 128):
    hh = 2/n; g = np.linspace(-1, 1, n + 1); GX, GY = np.meshgrid(g, g, indexing="ij")
    U = exact_np(GX, GY); interior = np.zeros_like(U, bool); interior[1:-1, 1:-1] = True
    interior &= inside(GX, GY) & ~((GX >= 0) & (GY <= 0)); idx = -np.ones(U.shape, int)
    idx[interior] = np.arange(interior.sum()); rows, cols, vals = [], [], []
    b = np.zeros(interior.sum())
    for i, j in zip(*np.nonzero(interior)):
        k = idx[i, j]; rows.append(k); cols.append(k); vals.append(4.0)
        for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            if interior[i + di, j + dj]: rows.append(k); cols.append(idx[i + di, j + dj]); vals.append(-1.0)
            else: b[k] += U[i + di, j + dj]
    A = sp.csc_matrix((vals, (rows, cols)), shape=(len(b), len(b)))
    Uh = U.copy(); Uh[interior] = spla.spsolve(A, b); Ee = np.abs(Uh - U)[interior]
    R = np.hypot(GX, GY)[interior]
    print(f"              1/{n//2:<4d}  {len(b):7d}    {Ee.max():.3e}   {Ee[R > 0.25].max():.3e}")
g = np.linspace(-1, 1, 201); GX, GY = np.meshgrid(g, g, indexing="ij"); M = inside(GX, GY)
EP = np.full(GX.shape, np.nan); EP[M] = E
np.savez("../../numerical_results/chapter05/laplace_lshape_data.npz", E=EP)
