# Program 6.9: the delay equation y'(t) = -y(t - 1), y = 1 on [-1, 0], on
# [0, 5].  Exact solution by the method of steps (piecewise polynomials,
# computed with sympy); RK4 with Hermite interpolation; a single PINN on
# [0, 5]; and a "method-of-steps PINN" with one network per unit interval.
import numpy as np, sympy as sp, torch
from dde_lib import rk4_dde
from frac_lib import mlp, train, d

t = sp.symbols("t"); pieces = [sp.Integer(1)]            # pieces[k] = y on [k-1, k]
for k in range(5):
    prev = pieces[-1]
    pieces.append(sp.expand(prev.subs(t, k) - sp.integrate(prev.subs(t, t - 1), (t, k, t))))
for k in range(1, 6):
    print(f"y on [{k-1},{k}]:  {sp.sstr(pieces[k])}")
fs = [sp.lambdify(t, p, "numpy") for p in pieces[1:]]
def exact(x):
    x = np.asarray(x, dtype=float); k = np.clip(np.floor(x).astype(int), 0, 4)
    return np.choose(k, [g(x) + 0*x for g in fs])
print("jump of the (k+1)th derivative at t = k, k = 0..4:",
      [sp.diff(pieces[k+1], t, k+1).subs(t, k) - sp.diff(pieces[k], t, k+1).subs(t, k) for k in range(5)])
tt = np.linspace(0, 5, 501)
print("RK4 + Hermite:   h      max error")
for h in (0.1, 0.05, 0.025):
    T, Y, _ = rk4_dde(lambda s, y, z: -z, lambda s: np.ones_like(s), 1.0, 5.0, h)
    print(f"              {h:.3f}    {np.abs(Y - exact(T)).max():.3e}")
Tt = torch.tensor(tt).reshape(-1, 1)
tc = torch.linspace(0, 5, 501)[1:].reshape(-1, 1)
net = mlp(seed=0); u = lambda s: 1 + s*net(s)
def loss():
    x = tc.clone().requires_grad_(True); U = u(x)
    lagv = torch.where(x - 1 < 0, torch.ones_like(x), u(x - 1))
    return torch.mean((d(U, x) + lagv)**2)
h = train(net.parameters(), loss, adam=3000, lbfgs=1500)
with torch.no_grad(): Es = np.abs(u(Tt).numpy().ravel() - exact(tt))
print(f"single PINN on [0, 5]:    final loss {h[-1]:.3e}, max error {Es.max():.3e}")
nets, total, starts = [], 0, [1.0]
def U(s):                                                  # piecewise network solution
    s = s.reshape(-1, 1); out = torch.ones_like(s)
    for k, nk in enumerate(nets):
        m = (s >= k) & (s <= k + 1)
        out = torch.where(m, starts[k] + (s - k)*nk(s - k), out)
    return out
for k in range(5):
    nk = mlp(seed=0); x0 = torch.linspace(k, k + 1, 101)[1:].reshape(-1, 1)
    lag_fixed = (torch.ones_like(x0) if k == 0 else U(x0 - 1)).detach()
    uk = lambda s: starts[k] + (s - k)*nk(s - k)
    def lossk():
        x = x0.clone().requires_grad_(True)
        return torch.mean((d(uk(x), x) + lag_fixed)**2)
    hk = train(nk.parameters(), lossk, adam=1500, lbfgs=500); total += len(hk)
    nets.append(nk)
    with torch.no_grad(): starts.append(uk(torch.tensor([[k + 1.0]])).item())
with torch.no_grad(): Em = np.abs(U(Tt).numpy().ravel() - exact(tt))
print(f"method-of-steps PINN:     {total} evaluations,  max error {Em.max():.3e}")
np.savez("../../numerical_results/chapter06/dde_steps.npz", tt=tt, ye=exact(tt), Es=Es, Em=Em)
