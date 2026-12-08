# Program 7.7: domain decomposition for -u'' = f on (0, 1) with
# u = sin(2 pi x) + 0.5 tanh(30(x - 0.6)) (a smooth wave plus a steep layer).
# Single PINN (width 20, depth 3, 901 parameters, 256 points) against four
# subdomains [0,1/4], ..., [3/4,1], one network each (width 14, depth 2,
# 253 parameters, 64 points each), joined by interface conditions:
#   cPINN-type: continuity of u and of the flux u';
#   XPINN-type: u matched to the average of the two networks and continuity of
#               the residual (the original XPINN interface terms);
#   XPINN + flux: the XPINN terms plus flux continuity.
# Dirichlet data built into the first and last subdomain.  Adam 3000 + L-BFGS 1000.
import numpy as np, torch
from pinn_lib import mlp, train, d, Timer

pi = np.pi
ue = lambda x: np.sin(2*pi*x) + 0.5*np.tanh(30*(x - 0.6))
def f(x):
    t = torch.tanh(30*(x - 0.6)); return (2*pi)**2*torch.sin(2*pi*x) + 0.5*2*900*t*(1 - t*t)
g0, g1 = ue(0.0), ue(1.0); xt = np.linspace(0, 1, 2001)
def single():
    net = mlp(seed=0); X = torch.linspace(0, 1, 258)[1:-1].reshape(-1, 1)
    u = lambda x: g0 + (g1 - g0)*x + x*(1 - x)*net(x)
    def loss():
        x = X.clone().requires_grad_(True); return torch.mean((d(d(u(x), x), x) + f(x))**2)
    with Timer() as tm: train(net.parameters(), loss, adam=3000, lbfgs=1000)
    with torch.no_grad(): up = u(torch.tensor(xt).reshape(-1, 1)).numpy().ravel()
    return up, tm.s, 901
def decomposed(kind, n=4):
    e = np.linspace(0, 1, n + 1); nets = [mlp(width=14, depth=2, seed=i) for i in range(n)]
    def u(i, x):
        a, b = e[i], e[i + 1]; N = nets[i](2*(x - a)/(b - a) - 1)
        if i == 0: return g0 + (x - a)*N
        if i == n - 1: return g1 + (b - x)*N
        return N
    Xs = [torch.linspace(e[i], e[i + 1], 66)[1:-1].reshape(-1, 1) for i in range(n)]
    def loss():
        L = 0
        for i in range(n):
            x = Xs[i].clone().requires_grad_(True); L = L + torch.mean((d(d(u(i, x), x), x) + f(x))**2)
        for i in range(n - 1):
            x = torch.tensor([[e[i + 1]]], requires_grad=True)
            ul, ur = u(i, x), u(i + 1, x); dl, dr = d(ul, x), d(ur, x)
            if kind == "cPINN": L = L + 100*((ul - ur)**2 + (dl - dr)**2).sum()
            else:
                avg = (ul + ur)/2; rl = d(dl, x) + f(x); rr = d(dr, x) + f(x)
                L = L + 100*((ul - avg)**2 + (ur - avg)**2).sum() + ((rl - rr)**2).sum()
                if kind == "XPINN+flux": L = L + 100*((dl - dr)**2).sum()
        return L
    P = [p for m in nets for p in m.parameters()]
    with Timer() as tm: train(P, loss, adam=3000, lbfgs=1000)
    X = torch.tensor(xt).reshape(-1, 1); idx = np.minimum((xt*n).astype(int), n - 1)
    with torch.no_grad(): up = np.choose(idx, [u(i, X).numpy().ravel() for i in range(n)])
    return up, tm.s, sum(p.numel() for p in P)
print("method         parameters   max error   errors on the four quarters                 time (s)")
out = {}
for name, fn in (("single PINN", single), ("cPINN", lambda: decomposed("cPINN")),
                 ("XPINN", lambda: decomposed("XPINN")), ("XPINN + flux", lambda: decomposed("XPINN+flux"))):
    up, t, npar = fn(); E = np.abs(up - ue(xt)); q = [E[(xt >= k/4) & (xt <= (k + 1)/4)].max() for k in range(4)]
    print(f"{name:13s}  {npar:5d}        {E.max():.3e}   " + " ".join(f"{v:.2e}" for v in q) + f"   {t:6.1f}")
    out[name.replace(" ", "_").replace("+", "p")] = up
np.savez("../../numerical_results/chapter07/domain_decomp.npz", xt=xt, ue=ue(xt), **out)
