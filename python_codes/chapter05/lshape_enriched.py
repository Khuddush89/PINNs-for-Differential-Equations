# Program 5.x: singular-function enrichment for the L-shaped domain of
# Program 5.9: u = c S(r, theta) + N(x, y) with S = r^{2/3} sin(2 theta/3) and
# a trainable scalar c (initial value 0); otherwise identical to Program 5.9.
import math, numpy as np, torch
from pde_pinn import mlp, sobol, lap, train

def S(X):
    x, y = X[:, :1], X[:, 1:]
    th = torch.remainder(torch.atan2(y, x), 2*math.pi)
    return (x*x + y*y)**(1/3)*torch.sin(2*th/3)
inside = lambda x, y: ~((x >= 0) & (y <= 0))
P = sobol(2730, [-1, -1], [1, 1]).detach(); P = P[inside(P[:, 0], P[:, 1])]
X = P.clone().requires_grad_(True)
s = torch.linspace(0, 1, 41)[:-1]
segs = [((0, 0), (1, 0)), ((1, 0), (1, 1)), ((1, 1), (-1, 1)), ((-1, 1), (-1, -1)),
        ((-1, -1), (0, -1)), ((0, -1), (0, 0))]
Xb = torch.cat([torch.stack([a[0] + (b[0] - a[0])*s, a[1] + (b[1] - a[1])*s], 1) for a, b in segs])
gb = S(Xb)
net = mlp(width=32, depth=3, seed=0); c = torch.zeros(1, requires_grad=True)
u = lambda X: c*S(X) + net(X)
# the Laplacian of S vanishes away from the corner; no collocation point is at r = 0
h = train(list(net.parameters()) + [c], lambda: torch.mean(lap(u(X), X)**2)
          + torch.mean((u(Xb) - gb)**2), adam=2000, lbfgs=1000)
g = np.linspace(-1, 1, 201); GX, GY = np.meshgrid(g, g, indexing="ij"); m = inside(GX, GY)
Gt = torch.tensor(np.stack([GX[m], GY[m]], 1))
with torch.no_grad(): E = (u(Gt) - S(Gt)).abs().numpy().ravel()
r = np.hypot(GX[m], GY[m])
print(f"enriched PINN: c = {c.item():.6f}, final loss {h[-1]:.3e}, max error {E.max():.3e},")
print(f"               max error for r > 0.25: {E[r > 0.25].max():.3e}")
