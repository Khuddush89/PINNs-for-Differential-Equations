# Program 5.x: an interface problem.  -div(a grad u) = f in (0,1)^2, u = 0 on
# the boundary, with a = 1 for x < 1/2 and a = 10 for x > 1/2.  Exact
# u = phi(x) sin(pi y) / a(x), phi = 8 x (1 - x)(x - 1/2): u is continuous, a u_x
# is continuous, but u_x jumps at x = 1/2;  f = (pi^2 phi - phi'') sin(pi y).
# (a) one network (smooth), residual -a Laplace u - f;  (b) one network per
# subdomain with soft interface conditions [u] = 0, [a u_x] = 0;  FD with
# the flux form (interface on a grid line).
import math, numpy as np, torch
import scipy.sparse as sp, scipy.sparse.linalg as spla
from pde_pinn import mlp, grid, sobol, D, lap, train

pi = math.pi
phi = lambda x: 8*x*(1 - x)*(x - 0.5)
f = lambda X: (pi**2*phi(X[:, :1]) - 8*(3 - 6*X[:, :1]))*torch.sin(pi*X[:, 1:])
acoef = lambda x: torch.where(x < 0.5, torch.ones_like(x), 10*torch.ones_like(x))
exact = lambda X: phi(X[:, :1])*torch.sin(pi*X[:, 1:])/acoef(X[:, :1])
bub = lambda X: X[:, :1]*(1 - X[:, :1])*X[:, 1:]*(1 - X[:, 1:])
X = sobol(2048, [0, 0], [1, 1]); Xt = grid(101, interior=False).detach()
L, R = X[X[:, 0] < 0.5].detach().requires_grad_(True), X[X[:, 0] >= 0.5].detach().requires_grad_(True)
yi = torch.linspace(0, 1, 66)[1:-1].reshape(-1, 1); XI = torch.cat([0.5 + 0*yi, yi], 1).requires_grad_(True)
print("variant              final loss   max error   max error for |x - 1/2| < 0.1")
near = (Xt[:, 0] - 0.5).abs() < 0.1
net = mlp(width=32, depth=3, seed=0); u = lambda X: 16*bub(X)*net(X)
h = train(net.parameters(), lambda: torch.mean((-acoef(X[:, :1])*lap(u(X), X) - f(X))**2/100),
          adam=2000, lbfgs=1000)
with torch.no_grad(): E = (u(Xt) - exact(Xt)).abs().ravel()
print(f"one network          {h[-1]:.3e}    {E.max().item():.3e}   {E[near].max().item():.3e}")
n1, n2 = mlp(width=32, depth=3, seed=0), mlp(width=32, depth=3, seed=1)
u1 = lambda X: 16*bub(X)*n1(X); u2 = lambda X: 16*bub(X)*n2(X)
def loss2():
    r1 = -lap(u1(L), L) - f(L); r2 = -10*lap(u2(R), R) - f(R)
    U1, U2 = u1(XI), u2(XI)
    jump = (U1 - U2)**2 + (D(U1, XI, 0) - 10*D(U2, XI, 0))**2
    return (torch.sum(r1**2) + torch.sum(r2**2/100))/X.shape[0] + 10*torch.mean(jump)
h = train(list(n1.parameters()) + list(n2.parameters()), loss2, adam=2000, lbfgs=1000)
with torch.no_grad():
    U = torch.where(Xt[:, :1] < 0.5, u1(Xt), u2(Xt)); E = (U - exact(Xt)).abs().ravel()
print(f"two networks         {h[-1]:.3e}    {E.max().item():.3e}   {E[near].max().item():.3e}")
print("FD (flux form):  h      max error")
for n in (16, 32, 64):
    hh = 1/n; x = np.linspace(0, 1, n + 1); xm = (x[:-1] + x[1:])/2; am = np.where(xm < 0.5, 1.0, 10.0)
    Tx = sp.diags([-am[1:-1], am[:-1] + am[1:], -am[1:-1]], [-1, 0, 1], (n - 1, n - 1))/hh**2
    Ty = sp.diags([-1.0, 2.0, -1.0], [-1, 0, 1], (n - 1, n - 1))/hh**2
    an = np.where(x[1:-1] < 0.5, 1.0, np.where(x[1:-1] > 0.5, 10.0, 5.5))       # node coefficient for -a u_yy
    A = sp.kron(Tx, sp.eye(n - 1)) + sp.kron(sp.diags(an), Ty)
    Xg, Yg = np.meshgrid(x[1:-1], x[1:-1], indexing="ij")
    F = (pi**2*(8*Xg*(1 - Xg)*(Xg - 0.5)) - 8*(3 - 6*Xg))*np.sin(pi*Yg)
    Ue = 8*Xg*(1 - Xg)*(Xg - 0.5)*np.sin(pi*Yg)/np.where(Xg < 0.5, 1.0, 10.0)
    Uh = spla.spsolve(A.tocsc(), F.ravel()).reshape(n - 1, n - 1)
    print(f"                1/{n:<4d}  {np.abs(Uh - Ue).max():.3e}")
