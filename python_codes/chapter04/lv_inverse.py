# Program 4.14: inverse Lotka-Volterra problem.  From 21 noisy samples
# (1% relative noise) of x(t) and y(t) on [0, 10], recover the four
# parameters a, b, c, d together with the solution.  The parameters are
# written as exp(p) to keep them positive; the initial guess is 0.8 for all.
import math, numpy as np, torch
from ode_pinn import mlp, points, d, train
from classical import rk4

true = np.array([1.0, 0.5, 1.0, 0.5]); T = 10.0
F = lambda t, z: np.array([true[0]*z[0] - true[1]*z[0]*z[1],
                           true[3]*z[0]*z[1] - true[2]*z[1]])
tr, Zr = rk4(F, 0, [1.0, 1.0], T, 10000)
rng = np.random.default_rng(1)
idx = np.arange(0, 10001, 500)                        # 21 sample times
td = torch.tensor(tr[idx]).reshape(-1, 1)
Zd = torch.tensor(Zr[idx]*(1 + 0.01*rng.standard_normal((21, 2))))

net = mlp(n_out=2, width=32, depth=3, seed=0)
p = torch.full((4,), math.log(0.8), requires_grad=True)
t = points(0, T, 201)
def loss():
    A, B, C, D = torch.exp(p)
    Z = net(t/T); x, y = Z[:, :1], Z[:, 1:]
    rx = d(x, t) - (A*x - B*x*y); ry = d(y, t) - (D*x*y - C*y)
    return torch.mean(rx**2 + ry**2) + torch.mean((net(td/T) - Zd)**2)
hist = train(list(net.parameters()) + [p], loss, adam=8000, lr=1e-3, lbfgs=2000)
est = torch.exp(p).detach().numpy()
print(f"final loss {hist[-1]:.3e}")
print("parameter   true     estimate   relative error")
for name, tv, ev in zip("abcd", true, est):
    print(f"    {name}       {tv:.2f}    {ev:.5f}     {abs(ev - tv)/tv:.2e}")
with torch.no_grad():
    Z = net(torch.tensor(tr).reshape(-1, 1)/T).numpy()
print(f"max error of the reconstructed x, y: {np.abs(Z - Zr).max():.3e}")
np.savez("../../numerical_results/chapter04/lv_inverse_data.npz",
         t=tr[::10], Z=Z[::10], Zr=Zr[::10], td=tr[idx], Zd=Zd.numpy())
