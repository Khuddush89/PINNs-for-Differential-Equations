# Program 5.x: the smallest eigenvalue of -Laplace on the unit square with
# zero boundary values (exact 2 pi^2) by minimising the Rayleigh quotient
#   R(u) = int |grad u|^2 / int u^2,   u = x(1-x)y(1-y) N(x, y),
# with both integrals estimated at the same 4096 Sobol points; compared
# with the five-point eigenvalue (8/h^2) sin^2(pi h/2).
import math, numpy as np, torch
from pde_pinn import mlp, sobol, D, train

pi = math.pi
X = sobol(4096, [0, 0], [1, 1]); Xt = sobol(65536, [0, 0], [1, 1], seed=1)
net = mlp(width=32, depth=3, seed=0)
u = lambda X: X[:, :1]*(1 - X[:, :1])*X[:, 1:]*(1 - X[:, 1:])*net(X)
def R(X):
    U = u(X); return (D(U, X, 0)**2 + D(U, X, 1)**2).mean()/(U**2).mean()
h = train(net.parameters(), lambda: R(X), adam=2000, lbfgs=1000)
lam, lam_t = R(X).item(), R(Xt).item()
print(f"PINN: Rayleigh quotient at training points {lam:.6f}, at 65536 test points {lam_t:.6f}")
print(f"      exact 2 pi^2 = {2*pi**2:.6f}, relative errors {abs(lam - 2*pi**2)/(2*pi**2):.2e}, "
      f"{abs(lam_t - 2*pi**2)/(2*pi**2):.2e}")
g = torch.linspace(0, 1, 101, dtype=torch.float64); GX, GY = torch.meshgrid(g, g, indexing="ij")
G = torch.stack([GX.ravel(), GY.ravel()], 1)
with torch.no_grad(): U = u(G).ravel()
U = U/U[50*101 + 50]                            # normalise to 1 at the centre (x = y = 1/2)
print(f"      max |u/u(1/2,1/2) - sin(pi x) sin(pi y)| = "
      f"{(U - torch.sin(pi*G[:, 0])*torch.sin(pi*G[:, 1])).abs().max().item():.3e}")
for n in (16, 32, 64):
    hh = 1/n; print(f"five-point, h = 1/{n:<3d}: {8/hh**2*math.sin(pi*hh/2)**2:.6f}, "
                    f"relative error {abs(8/hh**2*math.sin(pi*hh/2)**2 - 2*pi**2)/(2*pi**2):.2e}")
