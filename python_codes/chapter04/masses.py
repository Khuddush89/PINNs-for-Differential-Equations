# Program 4.15: two masses coupled by three springs, x'' + K x = 0 with
# K = [[2, -1], [-1, 2]], x(0) = (1, 0), x'(0) = 0 on [0, 2 pi]; a
# vector-valued PINN with hard initial conditions in second-order form,
# compared with the exact modal solution and with RK4.
import math, numpy as np, torch
from ode_pinn import mlp, points, d, train
from classical import rk4

T, r3 = 2*math.pi, math.sqrt(3.0)
K = torch.tensor([[2.0, -1.0], [-1.0, 2.0]])
def exact(s):   # modes (1, 1) with frequency 1 and (1, -1) with frequency sqrt(3)
    c1, c3 = np.cos(s), np.cos(r3*s)
    return np.stack([(c1 + c3)/2, (c1 - c3)/2], 1)

net = mlp(n_out=2, width=32, depth=3, seed=0)
x = lambda s: torch.tensor([[1.0, 0.0]]) + s**2*net(s/T)
t = points(0, T, 201)
def loss():
    X = x(t)
    acc = torch.cat([d(d(X[:, i:i+1], t), t) for i in range(2)], 1)
    return torch.mean(((acc + X @ K.T)**2).sum(1))
hist = train(net.parameters(), loss, adam=5000, lbfgs=2000)

s = torch.linspace(0, T, 2001).reshape(-1, 1).requires_grad_(True)
X = x(s); V = torch.cat([d(X[:, i:i+1], s) for i in range(2)], 1)
E = 0.5*(V**2).sum(1) + 0.5*((X @ K.T)*X).sum(1)
Xn, En = X.detach().numpy(), E.detach().numpy()
err = np.abs(Xn - exact(s.detach().numpy().ravel())).max()
print(f"PINN: final loss {hist[-1]:.3e}, max error {err:.3e}, "
      f"max energy deviation {np.abs(En - 1).max():.3e}")
F = lambda tt, z: np.array([z[2], z[3], -2*z[0] + z[1], z[0] - 2*z[1]])
for n in (50, 100, 200):
    tr, Z = rk4(F, 0, [1.0, 0.0, 0.0, 0.0], T, n)
    print(f"RK4, n = {n:3d}: max error {np.abs(Z[:, :2] - exact(tr)).max():.3e}")
np.savez("../../numerical_results/chapter04/masses_data.npz", t=s.detach().numpy().ravel(),
         x=Xn, ex=exact(s.detach().numpy().ravel()), E=En)
