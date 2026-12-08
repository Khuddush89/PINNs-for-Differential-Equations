# Program 6.16: the pantograph equation y'(t) = a y(t) + b y(q t), y(0) = 1,
# a = -1, b = 0.5, q = 0.5, on [0, 10].  Exact solution: the entire series
# y = sum c_k t^k with c_{k+1} = (a + b q^k) c_k/(k + 1), summed in 60 digits.
# RK4 with Hermite interpolation of the stored solution for y(q t) against a PINN.
import time, numpy as np, torch, mpmath
from dde_lib import hermite
from frac_lib import mlp, train, d

a, b, q, T = -1.0, 0.5, 0.5, 10.0
def exact(ts):
    with mpmath.workdps(60):
        c = [mpmath.mpf(1)]
        for k in range(200): c.append((a + b*mpmath.mpf(q)**k)*c[-1]/(k + 1))
        return np.array([float(mpmath.polyval(c[::-1], mpmath.mpf(float(s)))) for s in ts])
tt = np.linspace(0, T, 1001); ye = exact(tt)
print(f"exact: y(1) = {exact([1.0])[0]:.10f}, y(10) = {ye[-1]:.10f}")
print("RK4 + Hermite:   h      max error   order")
prev = None
for h in (0.2, 0.1, 0.05, 0.025):
    N = int(round(T/h)); t = h*np.arange(N + 1); y = np.empty(N + 1); F = np.empty(N + 1)
    y[0] = 1.0; F[0] = a + b
    def past(s, n, yn, Fn):          # y(s) for s <= t_n + h (Taylor step beyond t_n in the first steps)
        if s <= t[n]: return hermite(np.array([s]), t[:n+1], y[:n+1], F[:n+1])[0] if n > 0 else y[0]
        return yn + (s - t[n])*Fn
    for n in range(N):
        tn, yn = t[n], y[n]
        k1 = F[n]
        k2 = a*(yn + h/2*k1) + b*past(q*(tn + h/2), n, yn, k1)
        k3 = a*(yn + h/2*k2) + b*past(q*(tn + h/2), n, yn, k1)
        k4 = a*(yn + h*k3) + b*past(q*(tn + h), n, yn, k1)
        y[n+1] = yn + h/6*(k1 + 2*k2 + 2*k3 + k4); F[n+1] = a*y[n+1] + b*past(q*(tn + h), n, yn, k1)
    e = np.abs(y - exact(t)).max(); o = "" if prev is None else f"{np.log2(prev/e):.2f}"
    print(f"              {h:.3f}    {e:.3e}   {o}"); prev = e
tc = torch.linspace(0, T, 401)[1:].reshape(-1, 1)
net = mlp(width=30, seed=0); u = lambda s: 1 + s*net(s/T)
def loss():
    x = tc.clone().requires_grad_(True)
    return torch.mean((d(u(x), x) - a*u(x) - b*u(q*x))**2)
t0 = time.time(); h = train(net.parameters(), loss)
with torch.no_grad(): E = np.abs(u(torch.tensor(tt).reshape(-1, 1)).numpy().ravel() - ye)
print(f"PINN: final loss {h[-1]:.3e}, max error {E.max():.3e}, {time.time() - t0:.0f} s")
np.savez("../../numerical_results/chapter06/pantograph.npz", tt=tt, ye=ye, E=E)
