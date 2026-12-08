# Program 6.17: a state-dependent delay  y'(t) = -y(t - 1 - y(t)^2/2),
# y = 1 on t <= 0, on [0, 5].  The delayed argument depends on the solution,
# so the points where derivatives jump (after t = 1) are not grid points.
# RK4 + Hermite (reference h = 1/2000) against a PINN.
import time, numpy as np, torch
from dde_lib import hermite
from frac_lib import mlp, train, d

T = 5.0
def rk4(h):
    N = int(round(T/h)); t = h*np.arange(N + 1); y = np.empty(N + 1); F = np.empty(N + 1)
    def lagval(s, n):
        return 1.0 if s <= 0 else hermite(np.array([s]), t[:n+1], y[:n+1], F[:n+1])[0]
    f = lambda s, Y, n: -lagval(s - 1 - Y*Y/2, n)
    y[0] = 1.0; F[0] = f(0.0, 1.0, 0)
    for n in range(N):
        tn = t[n]; k1 = F[n]
        k2 = f(tn + h/2, y[n] + h/2*k1, n); k3 = f(tn + h/2, y[n] + h/2*k2, n)
        k4 = f(tn + h, y[n] + h*k3, n)
        y[n+1] = y[n] + h/6*(k1 + 2*k2 + 2*k3 + k4); F[n+1] = f(tn + h, y[n+1], n)
    return t, y, F
tr, yr, Fr = rk4(1/2000); ref = lambda s: hermite(np.asarray(s, float), tr, yr, Fr)
tt = np.linspace(0, T, 1001)
print("RK4 + Hermite:   h      max error   order    (reference h = 1/2000)")
prev = None
for h in (0.1, 0.05, 0.025, 0.0125):
    t, y, _ = rk4(h); e = np.abs(y - ref(t)).max(); o = "" if prev is None else f"{np.log2(prev/e):.2f}"
    print(f"              {h:.4f}   {e:.3e}   {o}"); prev = e
tc = torch.linspace(0, T, 501)[1:].reshape(-1, 1)
net = mlp(width=30, seed=0); u = lambda s: 1 + s*net(s/T)
def loss():
    x = tc.clone().requires_grad_(True); U = u(x); s = x - 1 - U*U/2
    z = torch.where(s <= 0, torch.ones_like(s), u(s))
    return torch.mean((d(U, x) + z)**2)
t0 = time.time(); h = train(net.parameters(), loss, adam=3000, lbfgs=1500)
with torch.no_grad(): E = np.abs(u(torch.tensor(tt).reshape(-1, 1)).numpy().ravel() - ref(tt))
print(f"PINN: final loss {h[-1]:.3e}, max error {E.max():.3e}, {time.time() - t0:.0f} s")
# first point where the delayed argument t - 1 - y^2/2 becomes positive
k = np.argmax(tr - 1 - yr**2/2 > 1)
print(f"derivative jumps: t = 1 (y = 0 there) and t = {tr[k]:.4f}, where t - 1 - y(t)^2/2 = 1")
