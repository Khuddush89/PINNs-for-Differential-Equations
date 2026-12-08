# Program 5.x: residual-based adaptive sampling for the Burgers benchmark
# of Program 5.10 (same network, trial function and budget).  Start with
# 2048 Sobol points; after every 500 Adam steps add the 256 points with the
# largest residual among 20000 random candidates (6 rounds, 3584 points at
# the end), then L-BFGS.
import math, numpy as np, torch
from pde_pinn import mlp, sobol, D, lap, train
from fd_pde import burgers_exact

pi, nu = math.pi, 0.01/math.pi
x = np.linspace(-1, 1, 201); ts = np.linspace(0, 1, 51)
Uex = np.stack([burgers_exact(x, t, nu) for t in ts], 1)
net = mlp(width=32, depth=4, seed=0)
u = lambda X: -torch.sin(pi*X[:, :1]) + X[:, 1:]*(1 - X[:, :1]**2)*net(X)
res = lambda U, X: D(U, X, 1) + U*D(U, X, 0) - nu*lap(U, X, dims=[0])
X = sobol(2048, [-1, 0], [1, 1]); g = torch.Generator().manual_seed(0); hist = []
for rnd in range(6):
    hist += train(net.parameters(), lambda: torch.mean(res(u(X), X)**2), adam=500, lbfgs=0)
    C = (torch.rand(20000, 2, generator=g, dtype=torch.float64)*torch.tensor([2.0, 1.0])
         + torch.tensor([-1.0, 0.0])).requires_grad_(True)
    r = res(u(C), C).abs().detach().ravel(); idx = torch.topk(r, 256).indices
    X = torch.cat([X.detach(), C.detach()[idx]]).requires_grad_(True)
    print(f"round {rnd + 1}: largest candidate residual {r.max().item():.3e}, "
          f"median x of added points {C[idx, 0].median().item():+.3f}")
hist += train(net.parameters(), lambda: torch.mean(res(u(X), X)**2), adam=0, lbfgs=2000)
G = torch.tensor(np.stack(np.meshgrid(x, ts, indexing="ij"), -1).reshape(-1, 2))
with torch.no_grad(): E = u(G).numpy().reshape(201, 51) - Uex
print(f"{X.shape[0]} points, final loss {hist[-1]:.3e}, {len(hist)} loss evaluations")
print(f"rel. L2 error {np.linalg.norm(E)/np.linalg.norm(Uex):.3e}, max error {np.abs(E).max():.3e}, "
      f"max error at t = 1: {np.abs(E[:, -1]).max():.3e}")
