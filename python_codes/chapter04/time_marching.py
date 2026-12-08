# Program 4.8: time marching for u'' + (2 pi)^2 u = 0 on [0, 8]: eight
# windows of length 1, each solved by its own PINN whose hard initial
# conditions are the values u, u' of the previous window at its end.
import math, numpy as np, torch
from ode_pinn import mlp, points, d, train

w = 2*math.pi
a, b = 1.0, 0.0                      # u and u' at the start of the window
tt_all, u_all = [], []
print(" window   final loss    error at window end")
for k in range(8):
    tk = float(k)
    net = mlp(width=32, depth=3, seed=0)
    u = lambda s, a=a, b=b, tk=tk: a + b*(s - tk) + (s - tk)**2*net(s - tk)
    t = points(tk, tk + 1, 51)
    def loss():
        U = u(t); return torch.mean(((d(d(U, t), t) + w**2*U)/w**2)**2)
    hist = train(net.parameters(), loss, adam=5000, lbfgs=1000)
    te = torch.tensor([[tk + 1.0]], requires_grad=True)
    ue = u(te); a, b = ue.item(), d(ue, te).item()
    print(f"   {k + 1}     {hist[-1]:.3e}     {a - math.cos(w*(tk + 1)): .3e}")
    tt = torch.linspace(tk, tk + 1, 101)[:-1].reshape(-1, 1)
    with torch.no_grad():
        tt_all.append(tt.numpy().ravel()); u_all.append(u(tt).numpy().ravel())
t = np.concatenate(tt_all); U = np.concatenate(u_all)
print(f"max error on [0,8]: {np.abs(U - np.cos(w*t)).max():.3e}")
np.savez("../../numerical_results/chapter04/time_marching_data.npz", t=t, u=U)
