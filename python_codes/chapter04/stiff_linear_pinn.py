# Program 4.17: PINNs for the stiff system of stiffness_demo.py on [0, 1].
# Trial functions u = u0 + t N(t) and u = u0 + (1 - e^{-1000 t}) N(t),
# each with uniform collocation points and with points graded towards t = 0.
import numpy as np, torch
from ode_pinn import mlp, d, train

A = 0.5*torch.tensor([[-1001.0, 999.0], [999.0, -1001.0]])
u0 = torch.tensor([[2.0, 0.0]])
exact = lambda s: torch.cat([torch.exp(-s) + torch.exp(-1000*s),
                             torch.exp(-s) - torch.exp(-1000*s)], 1)
grids = {"uniform": torch.linspace(0, 1, 201),
         "graded":  torch.cat([torch.zeros(1), torch.logspace(-5, 0, 200)])}
phis = {"t": lambda s: s, "1-exp(-1000t)": lambda s: 1 - torch.exp(-1000*s)}
tt = torch.cat([torch.zeros(1), torch.logspace(-6, 0, 4000)]).reshape(-1, 1)
out = {"t": tt.numpy().ravel()}
print("trial factor     points    final loss    max error   error for t >= 0.01")
for pname, phi in phis.items():
    for gname, g in grids.items():
        t = g.reshape(-1, 1).clone().requires_grad_(True)
        net = mlp(n_out=2, width=32, depth=3, seed=0)
        u = lambda s: u0 + phi(s)*net(s)
        def loss():
            U = u(t); dU = torch.cat([d(U[:, :1], t), d(U[:, 1:], t)], 1)
            return torch.mean((dU - U @ A.T)**2)
        hist = train(net.parameters(), loss, adam=5000, lbfgs=2000)
        with torch.no_grad():
            E = (u(tt) - exact(tt)).abs().max(dim=1).values
        print(f"{pname:15s}  {gname:8s}  {hist[-1]:.3e}     {E.max():.3e}   "
              f"{E[tt.ravel() >= 0.01].max():.3e}")
        with torch.no_grad():
            out[f"{'t' if pname == 't' else 'phi'}_{gname}"] = u(tt).numpy()
np.savez("../../numerical_results/chapter04/stiff_linear_data.npz", **out)
