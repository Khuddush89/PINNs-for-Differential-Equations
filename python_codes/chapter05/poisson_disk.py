# Program 5.10: a Poisson problem on a curved domain.  -Laplace u = 1 in
# the unit disk, u = g = e^x sin y on the circle; exact solution
# u = (1 - x^2 - y^2)/4 + e^x sin y.  Hard constraint with the
# distance-like factor 1 - x^2 - y^2 and the extension G = e^x sin y of
# the data, against soft boundary conditions.
import math, numpy as np, torch
from pde_pinn import mlp, sobol, lap, train

def in_disk(n, seed=0):
    P = sobol(n, [-1, -1], [1, 1], seed=seed).detach()
    return P[(P**2).sum(1) < 1].clone().requires_grad_(True)
exact = lambda X: (1 - (X**2).sum(1, keepdim=True))/4 + torch.exp(X[:, :1])*torch.sin(X[:, 1:])
G = lambda X: torch.exp(X[:, :1])*torch.sin(X[:, 1:])
X = in_disk(1300); th = torch.linspace(0, 2*math.pi, 201)[:-1]
Xb = torch.stack([torch.cos(th), torch.sin(th)], 1); gb = G(Xb)
Xt = in_disk(20000, seed=1).detach(); Xt = torch.cat([Xt, Xb])
print(f"{X.shape[0]} collocation points in the disk, {Xb.shape[0]} on the circle")
print("variant   final loss   max error    max error on the circle")
for mode in ("soft", "hard"):
    net = mlp(width=32, depth=3, seed=0)
    if mode == "soft":
        u = net; loss = lambda: torch.mean((-lap(u(X), X) - 1)**2) + torch.mean((u(Xb) - gb)**2)
    else:
        u = lambda X, net=net: G(X) + (1 - (X**2).sum(1, keepdim=True))*net(X)
        loss = lambda: torch.mean((-lap(u(X), X) - 1)**2)
    h = train(net.parameters(), loss, adam=2000, lbfgs=1000)
    with torch.no_grad():
        e = (u(Xt) - exact(Xt)).abs().max().item(); eb = (u(Xb) - exact(Xb)).abs().max().item()
    print(f"{mode:6s}    {h[-1]:.3e}    {e:.3e}    {eb:.3e}")
