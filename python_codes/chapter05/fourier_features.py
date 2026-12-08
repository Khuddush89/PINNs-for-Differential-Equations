# Program 5.x: Fourier features against spectral bias.  The problem of
# Program 5.4 with a = 8 (u = sin(8 pi x) sin(8 pi y)), same hard
# constraint, points and budget, but the network sees the 64 features
# cos(2 pi B x), sin(2 pi B x) with a fixed random 32 x 2 matrix B whose
# entries are N(0, sigma^2).  sigma = 0 means the plain network.
import math, torch
from pde_pinn import mlp, grid, sobol, lap, train, max_error, rel_l2

pi, a = math.pi, 8
X = sobol(2048, [0, 0], [1, 1]); Xt = grid(101, interior=False)
phi = lambda X: X[:, :1]*(1 - X[:, :1])*X[:, 1:]*(1 - X[:, 1:])
ex = lambda X: torch.sin(a*pi*X[:, :1])*torch.sin(a*pi*X[:, 1:])
print(" sigma   final loss    rel. L2 error   max error")
for sigma in (0, 1, 4, 10):
    if sigma == 0:
        net = mlp(width=32, depth=3, seed=0); feat = lambda X: X
    else:
        g = torch.Generator().manual_seed(0)
        B = sigma*torch.randn(2, 32, generator=g, dtype=torch.float64)
        feat = lambda X, B=B: torch.cat([torch.cos(2*pi*X@B), torch.sin(2*pi*X@B)], 1)
        net = mlp(n_in=64, width=32, depth=3, seed=0)
    u = lambda X, net=net, feat=feat: 16*phi(X)*net(feat(X))
    h = train(net.parameters(), lambda: torch.mean((-lap(u(X), X) - 2*(a*pi)**2*ex(X))**2/(2*(a*pi)**2)**2),
              adam=2000, lbfgs=1000)
    print(f"  {sigma:3d}    {h[-1]:.3e}     {rel_l2(u, ex, Xt):.3e}       {max_error(u, ex, Xt):.3e}")
