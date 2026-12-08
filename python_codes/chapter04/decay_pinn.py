# Program 4.3: PINNs for the decay problem u' = -k u, u(0) = 1 on [0, 1]
# for k = 1, 10, 50: soft initial condition, hard initial condition, and
# hard condition with the residual divided by k.
import numpy as np, torch
from ode_pinn import mlp, points, d, train, max_error

t = points(0, 1, 64)
t0 = torch.zeros(1, 1)
rows, curves = [], {}
for k in (1.0, 10.0, 50.0):
    exact = lambda s: torch.exp(-k*s)
    for variant in ("soft", "hard", "hard/k"):
        net = mlp(width=32, depth=2, seed=0)
        if variant == "soft":
            u = net
            loss = lambda: torch.mean((d(u(t), t) + k*u(t))**2) \
                           + torch.mean((u(t0) - 1)**2)
        else:
            u = lambda s: 1 + s*net(s)
            c = 1.0 if variant == "hard" else 1.0/k
            loss = lambda: torch.mean((c*(d(u(t), t) + k*u(t)))**2)
        hist = train(net.parameters(), loss, adam=3000, lr=1e-3, lbfgs=500)
        err = max_error(u, exact, 0, 1)
        rows.append((k, variant, hist[-1], err))
        if variant == "hard":
            tt = torch.linspace(0, 1, 401).reshape(-1, 1)
            with torch.no_grad():
                curves[f"k{int(k)}"] = (u(tt) - exact(tt)).numpy().ravel()
            curves[f"hist{int(k)}"] = np.array(hist)
print("   k    variant    final loss    max error")
for k, v, L, e in rows:
    print(f"{k:5.0f}    {v:7s}   {L:.3e}     {e:.3e}")
np.savez("../../numerical_results/chapter04/decay_data.npz",
         t=np.linspace(0, 1, 401), **curves)
