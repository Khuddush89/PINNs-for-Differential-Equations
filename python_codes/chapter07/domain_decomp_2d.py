# Program 7.8: domain decomposition in two dimensions.  -Lap u = f on the unit
# square, u = sin(pi x) sin(pi y) + 0.5 tanh(20(x - 0.6)), boundary values from u
# imposed by a penalty (weight 100).  Single PINN (width 20, depth 3, 921
# parameters, 20 x 20 interior grid, 80 boundary points) against two subdomains
# x < 0.5 and x > 0.5 (one network each, width 14, depth 2), 200 interior and 40
# boundary points each, joined at 20 interface points by
#   cPINN: continuity of u and of the flux u_x;   XPINN: u matched to the
#   average and continuity of the residual (no flux condition).
# Adam 3000 + L-BFGS 1000.  Errors on a 101 x 101 grid.  Baseline: the five-point
# finite-difference scheme on the same grid (h = 1/100), sparse direct solver.
import numpy as np, torch
import scipy.sparse as sp, scipy.sparse.linalg as spl
from pinn_lib import mlp, train, d, Timer

pi = np.pi
def ue(x, y): return np.sin(pi*x)*np.sin(pi*y) + 0.5*np.tanh(20*(x - 0.6))
def f(x, y):
    t = torch.tanh(20*(x - 0.6)); return 2*pi*pi*torch.sin(pi*x)*torch.sin(pi*y) + 400*t*(1 - t*t)
def lap(u, x, y): return d(d(u, x), x) + d(d(u, y), y)
def grid(x0, x1, n, m):                               # interior midpoint grid of a rectangle
    gx = x0 + (np.arange(n) + 0.5)*(x1 - x0)/n; gy = (np.arange(m) + 0.5)/m
    X, Y = np.meshgrid(gx, gy); return torch.tensor(X.reshape(-1, 1)), torch.tensor(Y.reshape(-1, 1))
def bpts(x0, x1, nb):                                 # boundary points on the outer boundary
    s = (np.arange(nb) + 0.5)/nb; P = [(x0 + (x1 - x0)*s, 0*s), (x0 + (x1 - x0)*s, 1 + 0*s)]
    if x0 == 0: P.append((0*s, s))
    if x1 == 1: P.append((1 + 0*s, s))
    X = np.concatenate([p[0] for p in P]); Y = np.concatenate([p[1] for p in P])
    return torch.tensor(X.reshape(-1, 1)), torch.tensor(Y.reshape(-1, 1)), torch.tensor(ue(X, Y).reshape(-1, 1))
xt = np.linspace(0, 1, 101); XT, YT = np.meshgrid(xt, xt); UE = ue(XT, YT)
def evaluate(fn):
    with torch.no_grad():
        U = fn(torch.tensor(XT.reshape(-1, 1)), torch.tensor(YT.reshape(-1, 1))).numpy().reshape(XT.shape)
    return np.abs(U - UE)
def single():
    net = mlp(n_in=2, seed=0); u = lambda x, y: net(torch.cat([x, y], 1))
    X, Y = grid(0, 1, 20, 20); BX, BY, BU = bpts(0, 1, 20)
    def loss():
        x, y = X.clone().requires_grad_(True), Y.clone().requires_grad_(True)
        return torch.mean((lap(u(x, y), x, y) + f(x, y))**2) + 100*torch.mean((u(BX, BY) - BU)**2)
    with Timer() as tm: train(net.parameters(), loss, adam=3000, lbfgs=1000)
    return evaluate(u), tm.s, sum(p.numel() for p in net.parameters())
def two(kind):
    nets = [mlp(n_in=2, width=14, depth=2, seed=i) for i in range(2)]; a = [(0, 0.5), (0.5, 1)]
    def u(i, x, y): return nets[i](torch.cat([4*(x - a[i][0]) - 1, 2*y - 1], 1))
    pts = [grid(*a[i], 10, 20) for i in range(2)]; bnd = [bpts(*a[i], 20) for i in range(2)]
    IY = torch.tensor(((np.arange(20) + 0.5)/20).reshape(-1, 1)); IX = 0.5 + 0*IY
    def loss():
        L = 0
        for i in range(2):
            x, y = pts[i][0].clone().requires_grad_(True), pts[i][1].clone().requires_grad_(True)
            BX, BY, BU = bnd[i]
            L = L + torch.mean((lap(u(i, x, y), x, y) + f(x, y))**2) + 100*torch.mean((u(i, BX, BY) - BU)**2)
        x, y = IX.clone().requires_grad_(True), IY.clone().requires_grad_(True)
        ul, ur = u(0, x, y), u(1, x, y)
        if kind == "cPINN":
            L = L + 100*torch.mean((ul - ur)**2 + (d(ul, x) - d(ur, x))**2)
        else:
            avg = (ul + ur)/2; rl = lap(ul, x, y) + f(x, y); rr = lap(ur, x, y) + f(x, y)
            L = L + 100*torch.mean((ul - avg)**2 + (ur - avg)**2) + torch.mean((rl - rr)**2)
        return L
    P = [p for m in nets for p in m.parameters()]
    with Timer() as tm: train(P, loss, adam=3000, lbfgs=1000)
    fn = lambda x, y: torch.where(x < 0.5, u(0, x, y), u(1, x, y))
    return evaluate(fn), tm.s, sum(p.numel() for p in P)
print("method        parameters   max error   max error x < 0.5   x > 0.5   time (s)")
out = {}
for name, run in (("single PINN", single), ("cPINN", lambda: two("cPINN")), ("XPINN", lambda: two("XPINN"))):
    E, t, n = run(); left = XT < 0.5
    print(f"{name:12s}  {n:5d}        {E.max():.3e}   {E[left].max():.3e}           {E[~left].max():.3e}  {t:6.1f}")
    out[name.replace(" ", "_")] = E
with Timer() as tf:
    m = 99; hh = 1/100; T = sp.diags([-1.0, 2.0, -1.0], [-1, 0, 1], shape=(m, m)); I = sp.identity(m)
    A = (sp.kron(I, T) + sp.kron(T, I))/hh**2; xi = xt[1:-1]; XI, YI = np.meshgrid(xi, xi)
    b = f(torch.tensor(XI), torch.tensor(YI)).numpy()
    g = UE.copy(); g[1:-1, 1:-1] = 0                    # boundary values enter the right-hand side
    b = b + (g[1:-1, :-2] + g[1:-1, 2:] + g[:-2, 1:-1] + g[2:, 1:-1])/hh**2
    U = UE.copy(); U[1:-1, 1:-1] = spl.spsolve(A.tocsc(), b.ravel()).reshape(m, m)
print(f"five-point FD    {m*m:5d} unknowns  {np.abs(U - UE).max():.3e}   {tf.s:.3f} s")
np.savez("../../numerical_results/chapter07/domain_decomp_2d.npz", x=xt, **out)
