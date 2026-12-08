# Program 5.x: unsteady incompressible Navier-Stokes equations in a periodic
# box: the Taylor-Green vortex on [0, 2 pi]^2 x [0, 1], nu = 0.05,
#   u = -cos x sin y F,  v = sin x cos y F,  p = -(cos 2x + cos 2y) F^2/4,  F = e^{-2 nu t}.
# Periodicity is built in through the input features (cos x, sin x, cos y,
# sin y, t); the initial velocity is imposed exactly: (u, v) = (u0, v0) + t (N1, N2).
import math, numpy as np, torch
from pde_pinn import mlp, sobol, D, lap, train

nu, tp = 0.05, 2*math.pi
X = sobol(4096, [0, 0, 0], [tp, tp, 1])
net = mlp(n_in=5, n_out=3, width=40, depth=3, seed=0)
def fields(X):
    x, y, t = X[:, :1], X[:, 1:2], X[:, 2:]
    N = net(torch.cat([torch.cos(x), torch.sin(x), torch.cos(y), torch.sin(y), t], 1))
    return -torch.cos(x)*torch.sin(y) + t*N[:, :1], torch.sin(x)*torch.cos(y) + t*N[:, 1:2], N[:, 2:]
def loss():
    U, V, P = fields(X)
    r1 = D(U, X, 2) + U*D(U, X, 0) + V*D(U, X, 1) + D(P, X, 0) - nu*lap(U, X, dims=[0, 1])
    r2 = D(V, X, 2) + U*D(V, X, 0) + V*D(V, X, 1) + D(P, X, 1) - nu*lap(V, X, dims=[0, 1])
    r3 = D(U, X, 0) + D(V, X, 1)
    return torch.mean(r1**2 + r2**2 + r3**2)
h = train(net.parameters(), loss, adam=2000, lbfgs=1000)
g = np.linspace(0, tp, 41); GX, GY = np.meshgrid(g, g, indexing="ij")
print(f"PINN: final loss {h[-1]:.3e}, {len(h)} loss evaluations")
print("   t     max err u   max err v   max err p (mean removed)   kinetic energy (exact)")
for tv in (0.0, 0.5, 1.0):
    G = torch.tensor(np.stack([GX.ravel(), GY.ravel(), tv + 0*GX.ravel()], 1))
    with torch.no_grad(): U, V, P = (q.numpy().ravel() for q in fields(G))
    F = math.exp(-2*nu*tv); x, y = GX.ravel(), GY.ravel()
    ue, ve, pe = -np.cos(x)*np.sin(y)*F, np.sin(x)*np.cos(y)*F, -(np.cos(2*x) + np.cos(2*y))*F*F/4
    P = P - (P - pe).mean(); m = (x < tp) & (y < tp)          # each periodic point once
    ke = 0.5*np.mean(U[m]**2 + V[m]**2)
    print(f"  {tv:.1f}    {np.abs(U - ue).max():.3e}   {np.abs(V - ve).max():.3e}   {np.abs(P - pe).max():.3e}"
          f"                  {ke:.6f} ({0.25*F*F:.6f})")
