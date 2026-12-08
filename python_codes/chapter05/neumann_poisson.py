# Program 5.x: mixed boundary conditions.  -Laplace u = (pi^2 - 1) sin(pi x) e^y
# in (0,1)^2, u = 0 on x = 0 and x = 1, and Neumann data du/dn = g on y = 0, 1
# (exact u = sin(pi x) e^y, so du/dn = -sin(pi x) at y = 0, e sin(pi x) at y = 1).
# PINNs: (a) all conditions soft; (b) Dirichlet hard via x(1-x) N, Neumann soft.
# Finite differences: five-point scheme with ghost points on y = 0, 1.
import math, numpy as np, torch
import scipy.sparse as sp, scipy.sparse.linalg as spla
from pde_pinn import mlp, grid, sobol, D, lap, train, max_error

pi = math.pi
exact = lambda X: torch.sin(pi*X[:, :1])*torch.exp(X[:, 1:])
f = lambda X: (pi**2 - 1)*exact(X)
X = sobol(1024, [0, 0], [1, 1]); s = torch.linspace(0, 1, 65)[1:-1].reshape(-1, 1)
XD = torch.cat([torch.cat([0*s, s], 1), torch.cat([1 + 0*s, s], 1)])           # x = 0, 1
XN0 = torch.cat([s, 0*s], 1).requires_grad_(True); XN1 = torch.cat([s, 1 + 0*s], 1).requires_grad_(True)
Xt = grid(101, interior=False)
print("variant                    final loss   max error   evaluations")
for mode in ("all soft", "Dirichlet hard"):
    net = mlp(width=32, depth=3, seed=0)
    u = net if mode == "all soft" else (lambda X, net=net: X[:, :1]*(1 - X[:, :1])*net(X))
    def loss():
        L = torch.mean((-lap(u(X), X) - f(X))**2)
        L = L + torch.mean((-D(u(XN0), XN0, 1) + torch.sin(pi*XN0[:, :1]))**2)
        L = L + torch.mean((D(u(XN1), XN1, 1) - math.e*torch.sin(pi*XN1[:, :1]))**2)
        if mode == "all soft": L = L + torch.mean(u(XD)**2)
        return L
    h = train(net.parameters(), loss, adam=2000, lbfgs=1000)
    print(f"{mode:24s}   {h[-1]:.3e}    {max_error(u, exact, Xt):.3e}   {len(h)}")
print("five-point with ghost points:  h      unknowns   max error")
for n in (16, 32, 64):
    hh = 1/n; x = np.linspace(0, 1, n + 1); y = np.linspace(0, 1, n + 1)
    nx, ny = n - 1, n + 1                          # unknowns: interior x, all y (incl. y = 0, 1)
    Tx = sp.diags([-1.0, 2.0, -1.0], [-1, 0, 1], (nx, nx))
    Ty = sp.diags([-1.0, 2.0, -1.0], [-1, 0, 1], (ny, ny)).tolil(); Ty[0, 1] = -2.0; Ty[-1, -2] = -2.0
    A = (sp.kron(Tx, sp.eye(ny)) + sp.kron(sp.eye(nx), Ty.tocsr()))/hh**2
    Xg, Yg = np.meshgrid(x[1:-1], y, indexing="ij")
    F = (pi**2 - 1)*np.sin(pi*Xg)*np.exp(Yg)
    # ghost values u(x, -h) = u(x, h) - 2h u_y(x, 0) and u(x, 1 + h) = u(x, 1 - h) + 2h u_y(x, 1)
    F[:, 0] -= 2/hh*np.sin(pi*Xg[:, 0])
    F[:, -1] += 2/hh*math.e*np.sin(pi*Xg[:, -1])
    U = spla.spsolve(A.tocsc(), F.ravel()).reshape(nx, ny)
    print(f"                              1/{n:<4d}  {nx*ny:6d}     {np.abs(U - np.sin(pi*Xg)*np.exp(Yg)).max():.3e}")
