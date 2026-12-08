# Program 7.6: loss balancing.  -u'' = f on (0, 1), u = sin(4 pi x) + x, with the
# boundary values u(0) = 0, u(1) = 1 imposed softly:
#     L = L_r + lam L_b,  L_r = mean r^2 (128 points),  L_b = u(0)^2 + (u(1) - 1)^2.
# Fixed weights lam = 1 and lam = 100 against learning-rate annealing
# (Wang, Teng and Perdikaris): every 10 steps
#     lam_hat = max|grad L_r| / mean|grad (L_b)|,  lam <- 0.9 lam + 0.1 lam_hat,
# and against the hard-constraint trial functions x + x(1-x)N(x) and
# x + sin(pi x)N(x).
# 6000 Adam steps (lr 1e-3; the weights adapt during this phase), then 1000
# L-BFGS iterations with the final weight frozen.
import numpy as np, torch
from pinn_lib import mlp, train, d, Timer

pi = np.pi; X = torch.linspace(0, 1, 128).reshape(-1, 1); xt = torch.linspace(0, 1, 1001).reshape(-1, 1)
F = (4*pi)**2*torch.sin(4*pi*X); ue = lambda x: np.sin(4*pi*x) + x
B = torch.tensor([[0.0], [1.0]])
def run(mode, lam0=1.0, seed=0):
    net = mlp(seed=seed); lam = [lam0]; hist = []
    if mode == "hard": u = lambda x: x + x*(1 - x)*net(x)
    elif mode == "hardsin": u = lambda x: x + torch.sin(pi*x)*net(x)
    else: u = net
    def parts():
        x = X.clone().requires_grad_(True); r = d(d(u(x), x), x) + F
        return torch.mean(r**2), torch.sum((u(B) - B)**2)
    def loss():
        Lr, Lb = parts(); return Lr + (0 if mode.startswith("hard") else lam[0]*Lb)
    def cb(it):
        if mode != "anneal" or it % 10: return
        Lr, Lb = parts(); P = list(net.parameters())
        gr = torch.cat([(g if g is not None else torch.zeros_like(p)).flatten()
                        for g, p in zip(torch.autograd.grad(Lr, P, retain_graph=True, allow_unused=True), P)])
        gb = torch.cat([g.flatten() for g in torch.autograd.grad(Lb, P)])
        lam[0] = 0.9*lam[0] + 0.1*(gr.abs().max()/gb.abs().mean()).item(); hist.append(lam[0])
    with Timer() as tm: train(net.parameters(), loss, adam=6000, lbfgs=1000, callback=cb)
    Lr, Lb = parts()
    with torch.no_grad(): E = (u(xt) - torch.tensor(ue(xt.numpy()))).abs().numpy().ravel()
    return E, Lr.item(), Lb.item(), lam[0], hist, tm.s
print("variant      seed 0: final lam   L_r         L_b          max error   | max error, seeds 1, 2")
out = {}
for name, mode, l0 in (("lam = 1", "fixed", 1.0), ("lam = 100", "fixed", 100.0),
                       ("annealing", "anneal", 1.0), ("hard x(1-x)", "hard", 0.0),
                       ("hard sin", "hardsin", 0.0)):
    E, Lr, Lb, lam, hist, t = run(mode, l0)
    lb = f"{Lb:.3e}" if not mode.startswith("hard") else "    -    "
    e12 = [run(mode, l0, s)[0].max() for s in (1, 2)]
    print(f"{name:12s}         {lam:9.3g}   {Lr:.3e}   {lb}    {E.max():.3e}   | {e12[0]:.3e}  {e12[1]:.3e}")
    out[mode + str(int(l0))] = E
    if mode == "anneal": out["lam_hist"] = np.array(hist)
np.savez("../../numerical_results/chapter07/loss_balance.npz", xt=xt.numpy().ravel(), **out)
