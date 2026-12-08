# Program 4.21: accuracy and cost of PINNs against classical methods on
# four test problems (PINN settings as in decay_pinn.py, bvp_linear.py,
# lotka_volterra.py and prothero_robinson.py).  Cost is counted as
# evaluations of the right-hand side (classical) or as residual
# evaluations = loss evaluations x collocation points (PINN); wall-clock
# times are also shown but vary between runs.
import math, time, numpy as np, torch
from ode_pinn import mlp, points, d, train, causal_loss, max_error
from classical import rk4, fd_bvp, shoot

rows = []
def timed(fn):
    t0 = time.perf_counter(); r = fn(); return r, time.perf_counter() - t0

# 1. decay u' = -u on [0, 1]
def pinn_decay():
    net = mlp(width=32, depth=2, seed=0); u = lambda s: 1 + s*net(s); t = points(0, 1, 64)
    h = train(net.parameters(), lambda: torch.mean((d(u(t), t) + u(t))**2), adam=3000, lbfgs=500)
    return max_error(u, lambda s: torch.exp(-s), 0, 1), len(h)*64
(e, c), T = timed(pinn_decay); rows.append(("decay", "PINN", e, c, T))
(r, T) = timed(lambda: rk4(lambda t, y: -y, 0, 1.0, 1, 10))
rows.append(("decay", "RK4, n = 10", np.abs(r[1][:, 0] - np.exp(-r[0])).max(), 40, T))

# 2. BVP -u'' + u = f, Dirichlet, on [0, 1]
pi = math.pi
def pinn_bvp():
    net = mlp(width=32, depth=2, seed=0); u = lambda s: s + s*(1 - s)*net(s); x = points(0, 1, 51)
    res = lambda: -d(d(u(x), x), x) + u(x) - (pi**2 + 1)*torch.sin(pi*x) - x
    h = train(net.parameters(), lambda: torch.mean(res()**2), adam=3000, lbfgs=1000)
    return max_error(u, lambda s: torch.sin(pi*s) + s, 0, 1), len(h)*51
(e, c), T = timed(pinn_bvp); rows.append(("BVP", "PINN", e, c, T))
(xU, T) = timed(lambda: fd_bvp(lambda s: 0*s, lambda s: 1 + 0*s,
                               lambda s: (pi**2 + 1)*np.sin(pi*s) + s, 0, 1, 0, 1, 160))
rows.append(("BVP", "FD, n = 160", np.abs(xU[1] - np.sin(pi*xU[0]) - xU[0]).max(), 159, T))
F = lambda x, u, v: u - (pi**2 + 1)*math.sin(pi*x) - x
(sh, T) = timed(lambda: shoot(F, 0, 1, 0, 1, 0.0, 1.0, n=20))
rows.append(("BVP", "shooting, n = 20", np.abs(sh[1] - np.sin(pi*sh[0]) - sh[0]).max(),
             4*20*(sh[3] + 2), T))

# 3. Lotka-Volterra on [0, 10]
Flv = lambda t, z: np.array([z[0] - 0.5*z[0]*z[1], 0.5*z[0]*z[1] - z[1]])
tr, Zr = rk4(Flv, 0, [1.0, 1.0], 10, 10000)
def pinn_lv():
    net = mlp(n_out=2, width=32, depth=3, seed=0); z = lambda s: torch.ones(1, 2) + s*net(s/10.0)
    t = points(0, 10.0, 200)
    def r2():
        Z = z(t); x, y = Z[:, :1], Z[:, 1:]
        a, b, c, dd = 1.0, 0.5, 1.0, 0.5
        return (d(x, t) - (a*x - b*x*y))**2 + (d(y, t) - (dd*x*y - c*y))**2
    h = train(net.parameters(), lambda: causal_loss(r2(), 20, 10.0), adam=5000, lbfgs=0)
    h += train(net.parameters(), lambda: r2().mean(), adam=0, lbfgs=2000)
    with torch.no_grad(): Z = z(torch.tensor(tr).reshape(-1, 1)).numpy()
    return np.abs(Z - Zr).max(), len(h)*200
(e, c), T = timed(pinn_lv); rows.append(("Lotka-Volterra", "PINN (causal)", e, c, T))
(r, T) = timed(lambda: rk4(Flv, 0, [1.0, 1.0], 10, 100))
rows.append(("Lotka-Volterra", "RK4, n = 100", np.abs(r[1] - Zr[::100]).max(), 400, T))

# 4. Prothero-Robinson, lam = 1e5, u(0) = 1, on [0, 2]
def pinn_pr():
    net = mlp(width=32, depth=2, seed=0); u = lambda s: 1 + s*net(s); t = points(0, 2, 201)
    r = lambda s: d(u(s), s) + 1e5*(u(s) - torch.cos(s)) + torch.sin(s)
    h = train(net.parameters(), lambda: torch.mean(r(t)**2), adam=3000, lbfgs=1000)
    return max_error(u, torch.cos, 0, 2, 4001), len(h)*201
(e, c), T = timed(pinn_pr); rows.append(("Prothero-Robinson", "PINN", e, c, T))
def ieuler(n):
    h, y, e = 2/n, 1.0, 0.0
    for k in range(1, n + 1):
        y = (y + h*1e5*math.cos(k*h) - h*math.sin(k*h))/(1 + h*1e5)
        e = max(e, abs(y - math.cos(k*h)))
    return e
(e, T) = timed(lambda: ieuler(20))
rows.append(("Prothero-Robinson", "implicit Euler, n = 20", e, 20, T))
with np.errstate(all="ignore"):
    (r, T) = timed(lambda: rk4(lambda s, y: -1e5*(y - math.cos(s)) - math.sin(s), 0, 1.0, 2, 80000))
rows.append(("Prothero-Robinson", "RK4, n = 80000", np.abs(r[1][:, 0] - np.cos(r[0])).max(),
             320000, T))

print("problem            method                   max error   evaluations   time (s)")
for p, m, e, c, T in rows:
    print(f"{p:18s} {m:23s}  {e:.3e}   {c:10d}    {T:.2g}")
