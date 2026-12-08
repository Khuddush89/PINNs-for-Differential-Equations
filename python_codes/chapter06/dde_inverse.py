# Program 6.12: identifying the rate r and the delay tau of Hutchinson's equation
# y' = r y (1 - y(t - tau)), y = 0.5 on [-tau, 0], from 50 samples on [0, 10]
# (r = 1.4, tau = 1; noise-free and 1% noise).  PINN with trainable (r, tau)
# against nonlinear least squares with the RK4 method of steps.
import time, numpy as np, torch
from scipy.optimize import least_squares
from dde_lib import rk4_dde, hermite
from frac_lib import mlp, train, d

T = 10.0
def solve(r, tau, h=0.01):
    t, y, F = rk4_dde(lambda s, y, z: r*y*(1 - z), lambda s: 0.5 + 0*s, tau, T, h); return t, y, F
t, y, F = solve(1.4, 1.0, 1e-3); ts = np.linspace(0.2, T, 50); clean = hermite(ts, t, y, F)
tc = torch.linspace(0, T, 501)[1:].reshape(-1, 1); Ts = torch.tensor(ts).reshape(-1, 1)
print(" noise   PINN: r        tau        time    |  least squares: r        tau        time")
for noise in (0.0, 0.01):
    data = clean*(1 + noise*np.random.default_rng(0).standard_normal(len(ts))); Dt = torch.tensor(data).reshape(-1, 1)
    net = mlp(width=30, seed=0); u = lambda s: 0.5 + s*net(s/T)
    r = torch.tensor([1.0], requires_grad=True); tau = torch.tensor([0.5], requires_grad=True)
    def loss():
        x = tc.clone().requires_grad_(True); U = u(x)
        z = torch.where(x - tau < 0, 0.5*torch.ones_like(x), u(x - tau))
        return torch.mean((d(U, x) - r*U*(1 - z))**2) + 10*torch.mean((u(Ts) - Dt)**2)
    t0 = time.time(); train(list(net.parameters()) + [r, tau], loss, adam=4000, lr=2e-3, lbfgs=1500); tp = time.time() - t0
    t0 = time.time()
    fit = least_squares(lambda p: hermite(ts, *solve(p[0], p[1])) - data, x0=[1.0, 0.5],
                        bounds=([0.1, 0.1], [5, 3]), xtol=1e-12, ftol=1e-12)
    print(f" {noise:.2f}        {r.item():.6f}   {tau.item():.6f}   {tp:4.0f} s  |           "
          f"{fit.x[0]:.6f}   {fit.x[1]:.6f}   {time.time() - t0:4.0f} s")
