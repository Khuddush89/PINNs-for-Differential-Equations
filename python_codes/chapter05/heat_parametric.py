# Program 5.x: a parametric PINN.  u_t = kappa u_xx on [0,1] x [0,1],
# u(x,0) = sin(pi x), u = 0 at x = 0, 1, for all kappa in [0.1, 1] at once:
# the network takes (x, t, kappa) as input.  Exact u = e^{-kappa pi^2 t} sin(pi x).
# One training, then (a) evaluation for several kappa and (b) identification
# of kappa from 20 noisy values by minimising over kappa with the trained net.
import math, numpy as np, torch
from scipy.optimize import minimize_scalar
from pde_pinn import mlp, sobol, D, lap, train

pi = math.pi
X = sobol(4096, [0, 0, 0.1], [1, 1, 1])
net = mlp(n_in=3, width=40, depth=3, seed=0)
u = lambda X: torch.sin(pi*X[:, :1]) + X[:, 1:2]*X[:, :1]*(1 - X[:, :1])*net(X)
def loss():
    U = u(X); return torch.mean((D(U, X, 1) - X[:, 2:]*lap(U, X, dims=[0]))**2)
h = train(net.parameters(), loss, adam=3000, lbfgs=2000)
print(f"one training: final loss {h[-1]:.3e}, {len(h)} loss evaluations")
x = torch.linspace(0, 1, 101, dtype=torch.float64); t = torch.linspace(0, 1, 101, dtype=torch.float64)
GX, GT = torch.meshgrid(x, t, indexing="ij")
print(" kappa   max error over [0,1]^2")
for k in (0.1, 0.25, 0.5, 0.75, 1.0):
    G = torch.stack([GX.ravel(), GT.ravel(), k + 0*GX.ravel()], 1)
    with torch.no_grad(): E = u(G).ravel() - torch.exp(-k*pi**2*G[:, 1])*torch.sin(pi*G[:, 0])
    print(f"  {k:4.2f}   {E.abs().max().item():.3e}")
rng = np.random.default_rng(0); xd, td = rng.random(20), 0.05 + 0.25*rng.random(20)
for kt in (0.3, 0.7):
    ud = np.exp(-kt*pi**2*td)*np.sin(pi*xd)*(1 + 0.01*rng.standard_normal(20))
    def mis(k):
        G = torch.tensor(np.stack([xd, td, k + 0*xd], 1))
        with torch.no_grad(): return float(((u(G).ravel().numpy() - ud)**2).mean())
    r = minimize_scalar(mis, bounds=(0.1, 1.0), method="bounded", options={"xatol": 1e-8})
    print(f" identification, true kappa {kt}: estimate {r.x:.6f}, {r.nfev} network evaluations of 20 points")
