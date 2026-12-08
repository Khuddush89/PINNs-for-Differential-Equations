# Program 7.12: a hybrid (grey-box) model.  The dynamics y' = -0.5 y + g(y) with
# the unknown term g(y) = 1.5 y^2/(1 + y^2) (two stable states, 0 and 2.618) are
# observed on two trajectories (y(0) = 0.3 and 1.0, 21 samples on [0, 10], noise
# 0.01).  Grey box: y' = -0.5 y + g_theta(y); black box: y' = h_theta(y); both
# networks have width 16, depth 2, sit inside an RK4 integrator (h = 0.1) and are
# trained by Adam (lr 0.01, 1500 steps) on the trajectory misfit.  Tested on new
# initial values 0.5 (between the training curves) and 3.5 (outside the range seen).
import numpy as np, torch
from pinn_lib import mlp, Timer

g = lambda y: 1.5*y**2/(1 + y**2); rhs = lambda y: -0.5*y + g(y)
def rk4(F, y0, n=100, h=0.1):
    ys = [y0]; y = y0
    for _ in range(n):
        k1 = F(y); k2 = F(y + h/2*k1); k3 = F(y + h/2*k2); k4 = F(y + h*k3)
        y = y + h/6*(k1 + 2*k2 + 2*k3 + k4); ys.append(y)
    return torch.stack(ys)                                   # (n+1, batch, 1)
y0 = torch.tensor([[0.3], [1.0]])
with torch.no_grad(): ref = rk4(rhs, y0, 1000, 0.01)[::50]   # fine reference at t = 0, 0.5, ..., 10
data = ref + 0.01*torch.tensor(np.random.default_rng(0).standard_normal(ref.shape))
models = {}
for name in ("grey box", "black box"):
    net = mlp(width=16, depth=2, seed=0)
    F = (lambda y, net=net: -0.5*y + net(y)) if name == "grey box" else (lambda y, net=net: net(y))
    opt = torch.optim.Adam(net.parameters(), lr=0.01)
    with Timer() as tm:
        for it in range(1500):
            opt.zero_grad(); L = torch.mean((rk4(F, y0)[::5] - data)**2); L.backward(); opt.step()
    models[name] = (F, net); print(f"{name}: final misfit {L.item():.3e}, training {tm.s:.1f} s")
print("test y(0)   t = 10: exact     grey box   black box")
yt = torch.tensor([[0.5], [3.5]])
with torch.no_grad():
    ex = rk4(rhs, yt, 1000, 0.01)[-1].ravel(); pr = {n: rk4(F, yt)[-1].ravel() for n, (F, _) in models.items()}
for i, y in enumerate((0.5, 3.5)):
    print(f"   {y:.1f}             {ex[i]:.4f}     {pr['grey box'][i]:.4f}     {pr['black box'][i]:.4f}")
ygrid = torch.linspace(0, 4, 401).reshape(-1, 1)
with torch.no_grad():
    G = models["grey box"][1](ygrid).ravel().numpy(); H = models["black box"][1](ygrid).ravel().numpy()
yy = ygrid.ravel().numpy(); inr = yy <= 2.6
print(f"max |g_theta - g| on [0, 2.6]: {np.abs(G - g(yy))[inr].max():.3e};  on [2.6, 4]: {np.abs(G - g(yy))[~inr].max():.3e}")
print(f"max |h_theta - (-0.5y + g)| on [0, 2.6]: {np.abs(H - rhs(yy))[inr].max():.3e};"
      f"  on [2.6, 4]: {np.abs(H - rhs(yy))[~inr].max():.3e}")
with torch.no_grad():
    tr = {n: rk4(F, yt).squeeze(-1).numpy() for n, (F, _) in models.items()}
    exf = rk4(rhs, yt, 1000, 0.01)[::10].squeeze(-1).numpy()
np.savez("../../numerical_results/chapter07/hybrid_ude.npz", y=yy, G=G, H=H, g=g(yy), rhs=rhs(yy),
         grey=tr["grey box"], black=tr["black box"], exact=exf, data=data.squeeze(-1).numpy())
