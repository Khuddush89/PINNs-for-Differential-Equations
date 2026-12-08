# Program 6.10: Hutchinson's delayed logistic equation y'(t) = r y(t)(1 - y(t - 1)),
# y = 0.5 on [-1, 0], r = 1.4 (just below the Hopf value pi/2), on [0, 15].
# Reference: RK4 + Hermite with h = 1/1000.  Compared: RK4 with h = 0.1 and
# 0.05, a single PINN on [0, 15], and a method-of-steps PINN (windows of
# length 1, one network each).
import time, numpy as np, torch
from dde_lib import rk4_dde, hermite
from frac_lib import mlp, train, d

r, T = 1.4, 15
f = lambda s, y, z: r*y*(1 - z); phi = lambda s: 0.5 + 0*s
tr, yr, Fr = rk4_dde(f, phi, 1.0, T, 1e-3)
ref = lambda s: hermite(np.asarray(s, float), tr, yr, Fr)
tt = np.linspace(0, T, 1501)
print("RK4 + Hermite:  h      max error   (reference h = 0.001)")
for h in (0.1, 0.05):
    t, y, _ = rk4_dde(f, phi, 1.0, T, h); print(f"             {h:.2f}    {np.abs(y - ref(t)).max():.3e}")
net = mlp(width=30, seed=0); u = lambda s: 0.5 + s*net(s/T)
tc = torch.linspace(0, T, 1501)[1:].reshape(-1, 1)
def loss():
    x = tc.clone().requires_grad_(True); Uv = u(x)
    z = torch.where(x - 1 < 0, 0.5*torch.ones_like(x), u(x - 1))
    return torch.mean((d(Uv, x) - r*Uv*(1 - z))**2)
t0 = time.time(); h = train(net.parameters(), loss, adam=3000, lbfgs=1500)
with torch.no_grad(): Es = np.abs(u(torch.tensor(tt).reshape(-1, 1)).numpy().ravel() - ref(tt))
print(f"single PINN on [0, 15]:  final loss {h[-1]:.3e}, max error {Es.max():.3e}, {time.time() - t0:.0f} s")
nets, starts, total, t0 = [], [0.5], 0, time.time()
def U(s):
    out = 0.5*torch.ones_like(s)
    for k, nk in enumerate(nets):
        out = torch.where((s >= k) & (s <= k + 1), starts[k] + (s - k)*nk(s - k), out)
    return out
for k in range(T):
    nk = mlp(seed=0); x0 = torch.linspace(k, k + 1, 101)[1:].reshape(-1, 1)
    z = (0.5*torch.ones_like(x0) if k == 0 else U(x0 - 1)).detach()
    uk = lambda s: starts[k] + (s - k)*nk(s - k)
    def lossk():
        x = x0.clone().requires_grad_(True); Uv = uk(x)
        return torch.mean((d(Uv, x) - r*Uv*(1 - z))**2)
    total += len(train(nk.parameters(), lossk, adam=1500, lbfgs=500)); nets.append(nk)
    with torch.no_grad(): starts.append(uk(torch.tensor([[k + 1.0]])).item())
with torch.no_grad(): Em = np.abs(U(torch.tensor(tt).reshape(-1, 1)).numpy().ravel() - ref(tt))
print(f"method-of-steps PINN:    {total} evaluations, max error {Em.max():.3e}, {time.time() - t0:.0f} s")
print("method-of-steps PINN, max error on [k, k+1] for k = 0, 3, 6, 9, 12, 14:")
print("   ", " ".join(f"{Em[(tt >= k) & (tt <= k + 1)].max():.1e}" for k in (0, 3, 6, 9, 12, 14)))
np.savez("../../numerical_results/chapter06/dde_hutchinson.npz", tt=tt, yr=ref(tt), Es=Es, Em=Em)
