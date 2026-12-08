# Program 7.18: seed sensitivity of two Chapter 7 results, with seeds 0, ..., 4:
# the damping c and stiffness k identified by the PINN of Program 7.2 (1 % noise,
# same data) and the max errors of the single PINN and of the cPINN of Program 7.7.
import numpy as np, torch
from pinn_lib import mlp, train, d

def osc(seed, lev=0.01, T=6.0):
    td = np.linspace(0, T, 40); w = np.sqrt(4 - 0.04)
    yd = np.exp(-0.2*td)*(np.cos(w*td) + 0.2/w*np.sin(w*td)) + lev*np.random.default_rng(0).standard_normal(40)
    Td, Yd = torch.tensor(td).reshape(-1, 1), torch.tensor(yd).reshape(-1, 1); tc = torch.linspace(0, T, 200).reshape(-1, 1)
    net = mlp(seed=seed); lc = torch.zeros(1, requires_grad=True); lk = torch.zeros(1, requires_grad=True)
    u = lambda t: net(t/T)
    def loss():
        t = tc.clone().requires_grad_(True); U = u(t); Ut = d(U, t)
        return torch.mean((u(Td) - Yd)**2) + torch.mean((d(Ut, t) + torch.exp(lc)*Ut + torch.exp(lk)*U)**2)/100
    train(list(net.parameters()) + [lc, lk], loss, adam=3000, lbfgs=1500)
    return np.exp(lc.item()), np.exp(lk.item())
pi = np.pi; ue = lambda x: np.sin(2*pi*x) + 0.5*np.tanh(30*(x - 0.6)); g0, g1 = ue(0.0), ue(1.0)
def f(x):
    t = torch.tanh(30*(x - 0.6)); return (2*pi)**2*torch.sin(2*pi*x) + 900*t*(1 - t*t)
xt = np.linspace(0, 1, 2001); Xt = torch.tensor(xt).reshape(-1, 1)
def single(seed):
    net = mlp(seed=seed); X = torch.linspace(0, 1, 258)[1:-1].reshape(-1, 1)
    u = lambda x: g0 + (g1 - g0)*x + x*(1 - x)*net(x)
    def loss():
        x = X.clone().requires_grad_(True); return torch.mean((d(d(u(x), x), x) + f(x))**2)
    train(net.parameters(), loss, adam=3000, lbfgs=1000)
    with torch.no_grad(): return np.abs(u(Xt).numpy().ravel() - ue(xt)).max()
def cpinn(seed, n=4):
    e = np.linspace(0, 1, n + 1); nets = [mlp(width=14, depth=2, seed=10*seed + i) for i in range(n)]
    def u(i, x):
        a, b = e[i], e[i + 1]; N = nets[i](2*(x - a)/(b - a) - 1)
        return g0 + (x - a)*N if i == 0 else (g1 + (b - x)*N if i == n - 1 else N)
    Xs = [torch.linspace(e[i], e[i + 1], 66)[1:-1].reshape(-1, 1) for i in range(n)]
    def loss():
        L = 0
        for i in range(n):
            x = Xs[i].clone().requires_grad_(True); L = L + torch.mean((d(d(u(i, x), x), x) + f(x))**2)
        for i in range(n - 1):
            x = torch.tensor([[e[i + 1]]], requires_grad=True); ul, ur = u(i, x), u(i + 1, x)
            L = L + 100*((ul - ur)**2 + (d(ul, x) - d(ur, x))**2).sum()
        return L
    train([p for m in nets for p in m.parameters()], loss, adam=3000, lbfgs=1000)
    idx = np.minimum((xt*n).astype(int), n - 1)
    with torch.no_grad(): return np.abs(np.choose(idx, [u(i, Xt).numpy().ravel() for i in range(n)]) - ue(xt)).max()
print(" seed   inverse oscillator: c    k           domain decomposition: single PINN   cPINN")
C, K, S, P = [], [], [], []
for seed in range(5):
    c, k = osc(seed); s, p = single(seed), cpinn(seed); C.append(c); K.append(k); S.append(s); P.append(p)
    print(f"   {seed}                      {c:.6f}  {k:.6f}                         {s:.3e}       {p:.3e}")
print(f" range of c: {min(C):.4f}-{max(C):.4f}; range of k: {min(K):.4f}-{max(K):.4f};"
      f" max/min error: single {max(S)/min(S):.1f}, cPINN {max(P)/min(P):.1f}")
