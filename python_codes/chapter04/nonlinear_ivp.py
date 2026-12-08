# Program 4.7: nonlinear first-order IVPs.  (a) Logistic equation
# u' = u(1 - u), u(0) = 0.1 on [0, 10], trained plainly and with causal
# weights; (b) Riccati equation u' = 1 + u^2, u(0) = 0 (exact tan t, which
# blows up at pi/2) on [0, T] for T approaching pi/2.
import math, numpy as np, torch
from ode_pinn import mlp, points, d, train, causal_loss, max_error

out = {}
# (a) logistic equation
T = 10.0
exact = lambda s: 1/(1 + 9*torch.exp(-s))
t = points(0, T, 100)
tt = torch.linspace(0, T, 401).reshape(-1, 1)
for mode in ("plain", "causal"):
    net = mlp(width=32, depth=2, seed=0)
    u = lambda s: 0.1 + s*net(s/T)
    r2 = lambda: (d(u(t), t) - u(t)*(1 - u(t)))**2
    if mode == "plain":
        hist = train(net.parameters(), lambda: r2().mean(), adam=4000, lbfgs=1000)
    else:   # Adam on the causal loss (20 chunks, eps = 10), then L-BFGS
        hist = train(net.parameters(), lambda: causal_loss(r2(), 20, 10.0),
                     adam=4000, lbfgs=0)
        hist += train(net.parameters(), lambda: r2().mean(), adam=0, lbfgs=1000)
    print(f"logistic, {mode:6s}: final loss {r2().mean().item():.3e}, "
          f"max error {max_error(u, exact, 0, T):.3e}, u(10) = {u(tt)[-1].item():.4f}")
    with torch.no_grad(): out["logistic_" + mode] = u(tt).numpy().ravel()

# (b) Riccati equation
print("Riccati u' = 1 + u^2:")
print("   T      tan T      final loss    max error   relative")
for T in (1.0, 1.4, 1.5, 1.55):
    net = mlp(width=32, depth=2, seed=0)
    u = lambda s: s*net(s/T)
    t = points(0, T, 101)
    loss = lambda: torch.mean((d(u(t), t) - 1 - u(t)**2)**2)
    hist = train(net.parameters(), loss, adam=4000, lbfgs=1000)
    e = max_error(u, torch.tan, 0, T)
    print(f"  {T:.2f}  {math.tan(T):8.4f}   {hist[-1]:.3e}     {e:.3e}   {e/math.tan(T):.2e}")
    tt = torch.linspace(0, T, 401).reshape(-1, 1)
    with torch.no_grad(): out[f"ric{int(100*T)}"] = u(tt).numpy().ravel()
np.savez("../../numerical_results/chapter04/nonlinear_ivp_data.npz", **out)
