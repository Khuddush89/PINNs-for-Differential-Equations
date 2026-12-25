# Program 7.14: a DeepONet for the antiderivative operator G(f)(x) = int_0^x f.
# Inputs: f drawn from a Gaussian random field (length scale 0.2) and read at
# 51 equally spaced sensors; outputs at 20 random points per function.
# Branch net 51 -> 40 -> 40 -> 40, trunk net 1 -> 40 -> 40 -> 40 (tanh),
# G(f)(y) ~ sum_k b_k(f) t_k(y) + b0.  1000 training functions, full-batch Adam,
# 5000 steps.  Tested on 200 new functions with length scale 0.2 (as in
# training) and 0.05 (rougher: out of distribution), against the composite
# trapezoidal rule applied to the same 51 sensor values.
import numpy as np, torch
from pinn_lib import mlp, grf, Timer

x = np.linspace(0, 1, 501); sens = slice(0, 501, 10)
def dataset(n, ell, seed):
    F = grf(n, x, ell, seed)
    G = np.concatenate([np.zeros((n, 1)), np.cumsum((F[:, 1:] + F[:, :-1])/2, 1)*(x[1] - x[0])], 1)
    return F, G
Ftr, Gtr = dataset(1000, 0.2, 0)
idx = np.random.default_rng(1).integers(0, 501, (1000, 20))
U = torch.tensor(Ftr[:, sens]); Y = torch.tensor(x[idx])[..., None]; S = torch.tensor(np.take_along_axis(Gtr, idx, 1))
branch, trunk = mlp(51, 40, 40, 2, seed=0), mlp(1, 40, 40, 2, seed=1); b0 = torch.zeros(1, requires_grad=True)
model = lambda U, Y: torch.einsum("bk,bpk->bp", branch(U), torch.tanh(trunk(Y))) + b0
P = list(branch.parameters()) + list(trunk.parameters()) + [b0]
opt = torch.optim.Adam(P, lr=1e-3)
with Timer() as tm:
    for it in range(5000):
        opt.zero_grad(); L = torch.mean((model(U, Y) - S)**2); L.backward(); opt.step()
with torch.no_grad(): L = torch.mean((model(U, Y) - S)**2)
print(f"training: {sum(p.numel() for p in P)} parameters, final mse {L.item():.3e}, {tm.s:.1f} s")
print("test set            DeepONet rel. L2 error   trapezoid (51 sensors)   DeepONet time   trapezoid time")
out = {}
for ell in (0.2, 0.05):
    Fte, Gte = dataset(200, ell, 7)
    Yall = torch.tensor(np.tile(x, (200, 1)))[..., None]
    with Timer() as t1, torch.no_grad(): Gp = model(torch.tensor(Fte[:, sens]), Yall).numpy()
    with Timer() as t2:
        xs = x[sens]; Fs = Fte[:, sens]
        Gs = np.concatenate([np.zeros((200, 1)), np.cumsum((Fs[:, 1:] + Fs[:, :-1])/2, 1)*(xs[1] - xs[0])], 1)
        Gt = np.array([np.interp(x, xs, gs) for gs in Gs])
    rel = lambda A: np.median(np.linalg.norm(A - Gte, axis=1)/np.linalg.norm(Gte, axis=1))
    print(f"length scale {ell:4.2f}      {rel(Gp):.3e}                {rel(Gt):.3e}                {t1.s:.4f} s        {t2.s:.4f} s")
    out[f"F{int(ell*100)}"] = Fte[:3]; out[f"G{int(ell*100)}"] = Gte[:3]; out[f"P{int(ell*100)}"] = Gp[:3]
print("(errors are medians over the 200 test functions)")
np.savez("../../numerical_results/chapter07/deeponet.npz", x=x, **out)
