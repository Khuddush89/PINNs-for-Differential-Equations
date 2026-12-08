# Program 4.19: the van der Pol oscillator x'' - mu (1 - x^2) x' + x = 0,
# x(0) = 2, x'(0) = 0.  A single PINN on [0, 8] for mu = 1, and time-
# marching PINNs (hard initial conditions in every window) for mu = 1 on
# [0, 8] and for mu = 10 on [0, 20] with windows of length 1 and 0.5,
# all against a Radau reference.
import time, numpy as np, torch
from scipy.integrate import solve_ivp
from ode_pinn import mlp, points, d, train

def reference(mu, T):
    F = lambda t, y: [y[1], mu*(1 - y[0]**2)*y[1] - y[0]]
    return solve_ivp(F, (0, T), [2.0, 0.0], method="Radau", rtol=1e-12,
                     atol=1e-12, dense_output=True)

def window(mu, a, b, tk, L, n):
    net = mlp(width=32, depth=3, seed=0)
    u = lambda s: a + b*(s - tk) + (s - tk)**2*net((s - tk)/L)
    t = points(tk, tk + L, n)
    def loss():
        X = u(t); X1 = d(X, t)
        return torch.mean((d(X1, t) - mu*(1 - X**2)*X1 + X)**2)
    hist = train(net.parameters(), loss, adam=3000, lbfgs=1000)
    return u, hist[-1]

out = {}
def march(mu, T, L, n):
    ref = reference(mu, T); a, b = 2.0, 0.0; err, Lmax, ts, xs = 0.0, 0.0, [], []
    for k in range(int(round(T/L))):
        u, Lk = window(mu, a, b, k*L, L, n)
        Lmax = max(Lmax, Lk)
        te = torch.tensor([[k*L + L]], requires_grad=True); ue = u(te)
        a, b = ue.item(), d(ue, te).item()
        s = torch.linspace(k*L, k*L + L, 201).reshape(-1, 1)
        with torch.no_grad(): X = u(s).numpy().ravel()
        err = max(err, np.abs(X - ref.sol(s.numpy().ravel())[0]).max())
        ts.append(s.numpy().ravel()); xs.append(X)
    key = f"{mu:g}_{L:g}"
    out["t" + key] = np.concatenate(ts); out["x" + key] = np.concatenate(xs)
    out["r" + key] = ref.sol(out["t" + key])[0]
    return err, Lmax, ref

u, L1 = window(1.0, 2.0, 0.0, 0.0, 8.0, 401)
ref = reference(1.0, 8.0); s = torch.linspace(0, 8, 2001).reshape(-1, 1)
with torch.no_grad(): e1 = np.abs(u(s).numpy().ravel() - ref.sol(s.numpy().ravel())[0]).max()
print(f"mu = 1  single PINN on [0,8]:                 loss {L1:.3e}, error {e1:.3e}")
for mu, T, L in ((1.0, 8.0, 1.0), (10.0, 20.0, 1.0), (10.0, 20.0, 0.5)):
    err, Lmax, ref = march(mu, T, L, 51)
    print(f"mu = {mu:<2.0f} marching, {int(round(T/L)):2d} windows of length {L:<3g}: "
          f"max loss {Lmax:.3e}, error {err:.3e}")
print(f"Radau reference for mu = 10: {ref.t.size - 1} steps, {ref.nfev} evaluations (rtol 1e-12)")
np.savez("../../numerical_results/chapter04/vanderpol_data.npz", **out)
