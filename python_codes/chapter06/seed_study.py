# Program 6.21: seed sensitivity.  The Gauss-Jacobi PINN of Program 6.3
# (D^a u = -u, a = 0.5) and the single PINN for y' = -y(t - 1) of Program 6.9
# (on [0, 5]), each trained with the seeds 0, ..., 4.
import math, numpy as np, torch
from frac_lib import ml, jacobi01, mlp, train, d

a = 0.5; tt = np.linspace(0, 1, 201); ue = ml(a, -tt**a)
sq, wq = jacobi01(20, -a, a - 1); sq, wq = torch.tensor(sq), torch.tensor(wq)
tc = torch.linspace(0, 1, 101)[1:].reshape(-1, 1); c = a/math.gamma(1 - a)
fs = [lambda t: 1 - t, lambda t: t**2/2 - 2*t + 1.5, lambda t: -t**3/6 + 1.5*t**2 - 4*t + 17/6,
      lambda t: t**4/24 - 2*t**3/3 + 15*t**2/4 - 8.5*t + 149/24,
      lambda t: -t**5/120 + 5*t**4/24 - 2*t**3 + 109*t**2/12 - 115*t/6 + 1769/120]
T5 = np.linspace(0, 5, 501); ye = np.choose(np.clip(np.floor(T5).astype(int), 0, 4), [f(T5) for f in fs])
td = torch.linspace(0, 5, 501)[1:].reshape(-1, 1)
print(" seed   fractional relaxation (GJ PINN)   delay equation (single PINN)")
E1, E2 = [], []
for seed in range(5):
    net = mlp(seed=seed); u = lambda s: 1 + s*net(s)
    def loss():
        S = (tc**a*sq**a).reshape(-1, 1).requires_grad_(True)
        g = d(u(S), S).reshape(len(tc), -1)
        return torch.mean((c*(g @ wq).reshape(-1, 1) + u(tc**a))**2)
    train(net.parameters(), loss)
    with torch.no_grad(): E1.append(np.abs(u(torch.tensor(tt**a).reshape(-1, 1)).numpy().ravel() - ue).max())
    net = mlp(seed=seed); v = lambda s: 1 + s*net(s)
    def loss2():
        x = td.clone().requires_grad_(True)
        return torch.mean((d(v(x), x) + torch.where(x - 1 < 0, torch.ones_like(x), v(x - 1)))**2)
    train(net.parameters(), loss2, adam=3000, lbfgs=1500)
    with torch.no_grad(): E2.append(np.abs(v(torch.tensor(T5).reshape(-1, 1)).numpy().ravel() - ye).max())
    print(f"   {seed}            {E1[-1]:.3e}                        {E2[-1]:.3e}")
print(f" max/min        {max(E1)/min(E1):.1f}                                {max(E2)/min(E2):.1f}")
