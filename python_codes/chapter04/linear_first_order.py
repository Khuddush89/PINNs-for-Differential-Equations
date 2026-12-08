# Program 4.4: a linear first-order IVP with a variable coefficient,
# u' + 2 t u = t, u(0) = 1 on [0, 2]; exact u = 1/2 + exp(-t^2)/2.
# PINN with the hard constraint u = 1 + t N(t), compared with Euler and
# RK4 on the same 41 points.
import numpy as np, torch
from ode_pinn import mlp, points, d, train, max_error
from classical import euler, rk4

exact = lambda s: 0.5 + 0.5*torch.exp(-s**2)
net = mlp(width=32, depth=2, seed=0)
u = lambda s: 1 + s*net(s)
t = points(0, 2, 41)
loss = lambda: torch.mean((d(u(t), t) + 2*t*u(t) - t)**2)
hist = train(net.parameters(), loss, adam=3000, lbfgs=500)
print(f"PINN: final loss {hist[-1]:.3e}, max error on [0,2] {max_error(u, exact, 0, 2):.3e}")
f = lambda s, y: s - 2*s*y
ue = lambda s: 0.5 + 0.5*np.exp(-s**2)
for name, method in (("Euler", euler), ("RK4", rk4)):
    tg, Y = method(f, 0, 1.0, 2, 40)
    e = np.abs(Y[:, 0] - ue(tg)).max()
    print(f"{name:5s} (h = 0.05): max error at the grid points {e:.3e}")
print("   t     PINN        exact       error")
with torch.no_grad():
    for s in (0.5, 1.0, 1.5, 2.0):
        v = u(torch.tensor([[s]])).item()
        print(f"  {s:.1f}  {v:.8f}  {ue(s):.8f}  {v - ue(s): .2e}")
tt = torch.linspace(0, 2, 401).reshape(-1, 1)
with torch.no_grad():
    np.savez("../../numerical_results/chapter04/linear_first_order_data.npz",
             t=tt.numpy().ravel(), u=u(tt).numpy().ravel(), hist=np.array(hist))
