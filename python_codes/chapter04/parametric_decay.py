# Program 4.23: a parametric PINN.  One network N(t, k) solves the whole
# family u' = -k u, u(0) = 1, k in [0.5, 5], through the trial function
# u(t, k) = 1 + t N(t, k).  Test on trained and unseen values of k, and
# use the trained network to identify k from noisy data.
import math, time, numpy as np, torch
from ode_pinn import mlp, d, train

tg, kg = torch.meshgrid(torch.linspace(0, 1, 41), torch.linspace(0.5, 5, 19), indexing="ij")
t = tg.reshape(-1, 1).clone().requires_grad_(True); k = kg.reshape(-1, 1)
net = mlp(n_in=2, width=40, depth=3, seed=0)
u = lambda s, kk: 1 + s*net(torch.cat([s, kk/5], 1))
loss = lambda: torch.mean((d(u(t, k), t) + k*u(t, k))**2)
t0 = time.perf_counter()
hist = train(net.parameters(), loss, adam=5000, lbfgs=2000)
print(f"training on {t.shape[0]} points: final loss {hist[-1]:.3e} "
      f"({time.perf_counter() - t0:.0f} s; times vary between runs)")
s = torch.linspace(0, 1, 501).reshape(-1, 1)
print("    k     max error   (k = 0.25, 5.5, 7 lie outside the training range)")
for kv in (0.25, 0.5, 1.0, 2.0, 3.3, 5.0, 5.5, 7.0):
    with torch.no_grad():
        e = (u(s, torch.full_like(s, kv)) - torch.exp(-kv*s)).abs().max().item()
    print(f"  {kv:4.2f}    {e:.3e}")
# identify k from 11 noisy samples of exp(-2.7 t) through the trained network
rng = np.random.default_rng(0)
td = torch.linspace(0, 1, 11).reshape(-1, 1)
ud = torch.exp(-2.7*td) + 0.01*torch.tensor(rng.standard_normal((11, 1)))
for p in net.parameters(): p.requires_grad_(False)
kk = torch.tensor([1.0], requires_grad=True)
opt = torch.optim.Adam([kk], lr=0.05)
for it in range(500):
    opt.zero_grad(); L = torch.mean((u(td, kk.expand(11, 1)) - ud)**2); L.backward(); opt.step()
print(f"identified k = {kk.item():.4f} (true 2.7) from 11 samples with noise 0.01")
