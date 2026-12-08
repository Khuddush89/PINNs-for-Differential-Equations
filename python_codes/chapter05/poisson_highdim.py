# Program 5.13: the Poisson equation in d dimensions,
#   -Laplace u = (pi^2/4) u in (0,1)^d,  u = g on the boundary,
# with exact solution u = (1/d) sum_i sin(pi x_i / 2), for d = 2, 4, 8, 16.
# PINN with soft boundary conditions (2000 interior and 1000 boundary
# Sobol points for every d) against the (2d+1)-point finite-difference
# method with 15 interior points per direction (only feasible for d <= 4).
import math, time, numpy as np, torch
import scipy.sparse as sp, scipy.sparse.linalg as spla
from pde_pinn import mlp, sobol, lap, train

pi = math.pi
ex = lambda X: torch.sin(pi*X/2).mean(1, keepdim=True)
print("  d   PINN final loss   PINN rel. L2   PINN max err   evals   time (s)")
for d in (2, 4, 8, 16):
    X = sobol(2000, [0]*d, [1]*d)
    B = sobol(1000, [0]*d, [1]*d, seed=1).detach(); rng = np.random.default_rng(d)
    B[np.arange(1000), rng.integers(0, d, 1000)] = torch.tensor(rng.integers(0, 2, 1000), dtype=B.dtype)
    gb = ex(B); Xt = torch.rand(10000, d, generator=torch.Generator().manual_seed(2), dtype=torch.float64)
    net = mlp(n_in=d, width=64, depth=3, seed=0); t0 = time.perf_counter()
    h = train(net.parameters(), lambda: torch.mean((-lap(net(X), X) - pi**2/4*ex(X))**2)
              + torch.mean((net(B) - gb)**2), adam=2000, lbfgs=1000)
    with torch.no_grad(): E = net(Xt) - ex(Xt); U = ex(Xt)
    print(f" {d:2d}   {h[-1]:.3e}        {(E.norm()/U.norm()).item():.3e}      "
          f"{E.abs().max().item():.3e}     {len(h)}   {time.perf_counter() - t0:.0f}")
print("  d   FD unknowns   FD max error   time (s)")
for d in (2, 3, 4):
    n = 15; hh = 1/(n + 1); x = np.linspace(0, 1, n + 2)
    T = sp.diags([-1.0, 2.0, -1.0], [-1, 0, 1], (n, n)); I = sp.eye(n); A = 0
    for k in range(d):
        M = sp.eye(1)
        for j in range(d): M = sp.kron(M, T if j == k else I)
        A = A + M
    A = (A/hh**2).tocsr()
    # right-hand side: f plus boundary contributions, via the exact solution on the full grid
    G = np.meshgrid(*([x]*d), indexing="ij"); Uf = sum(np.sin(pi*g/2) for g in G)/d
    inner = tuple([slice(1, -1)]*d); b = (pi**2/4*Uf[inner]).copy()
    for k in range(d):
        lo = [slice(1, -1)]*d; lo[k] = 0; hi = [slice(1, -1)]*d; hi[k] = -1
        idx0 = [slice(None)]*d; idx0[k] = 0; idx1 = [slice(None)]*d; idx1[k] = -1
        b[tuple(idx0)] += Uf[tuple(lo)]/hh**2; b[tuple(idx1)] += Uf[tuple(hi)]/hh**2
    t0 = time.perf_counter(); u, info = spla.cg(A, b.ravel(), rtol=1e-13, maxiter=10000)
    print(f"  {d}     {A.shape[0]:7d}      {np.abs(u - Uf[inner].ravel()).max():.3e}     "
          f"{time.perf_counter() - t0:.2g}")
