# Program 7.5: residual-based sampling for -u'' = f on (0, 1) with the steep
# solution u = tanh(40(x - 0.6)) + 0.2 x (Dirichlet data built into the trial
# function).  Same budget for every strategy: 32 collocation points,
# 4000 Adam steps (lr 1e-3) followed by 1000 L-BFGS iterations on the final
# points.  Strategies: fixed uniform grid; uniform random points redrawn every
# 250 steps; RAR (start with 16 points, add the 2 candidates with the largest
# residual every 250 steps); RAD (redraw all 32 points every 250 steps with
# density proportional to |r|/mean|r| + 1).  Seeds 0, 1, 2; the residual is
# reported as its root mean square on 2001 uniform points.
import numpy as np, torch
from pinn_lib import mlp, train, d, Timer

a = 40.0
ue = lambda x: np.tanh(a*(x - 0.6)) + 0.2*x
def f(x):                                            # f = -u''
    t = torch.tanh(a*(x - 0.6)); return 2*a*a*t*(1 - t*t)
g0, g1 = ue(0.0), ue(1.0)
cand = torch.linspace(0, 1, 2001).reshape(-1, 1); xt = torch.linspace(0, 1, 1001).reshape(-1, 1)
def run(strategy, seed=0):
    net = mlp(seed=seed); rng = np.random.default_rng(seed)
    u = lambda x: g0 + (g1 - g0)*x + x*(1 - x)*net(x)
    def res(x):
        x = x.clone().requires_grad_(True); return d(d(u(x), x), x) + f(x)
    st = {"X": torch.linspace(0, 1, 16 if strategy == "RAR" else 32).reshape(-1, 1)}
    if strategy == "random": st["X"] = torch.tensor(rng.random((32, 1)))
    def cb(it):
        if (it + 1) % 250 or it == 3999: return
        if strategy == "random": st["X"] = torch.tensor(rng.random((32, 1)))
        elif strategy in ("RAR", "RAD"):
            r = res(cand).detach().abs().numpy().ravel()
            if strategy == "RAR" and len(st["X"]) < 32:
                st["X"] = torch.cat([st["X"], cand[np.argsort(r)[-2:]]])
            elif strategy == "RAD":
                p = r/r.mean() + 1; p /= p.sum()
                st["X"] = cand[np.sort(rng.choice(len(cand), 32, replace=False, p=p))]
    loss = lambda: torch.mean(res(st["X"])**2)
    with Timer() as tm: h = train(net.parameters(), loss, adam=4000, lbfgs=1000, callback=cb)
    with torch.no_grad(): E = (u(xt) - torch.tensor(ue(xt.numpy()))).abs().numpy().ravel()
    rms = torch.sqrt(torch.mean(res(cand)**2)).item()
    return E, st["X"].numpy().ravel(), rms, tm.s
print("strategy   max error (seeds 0, 1, 2)            median      rms residual, seed 0   time (s)")
out = {}
for s in ("uniform", "random", "RAR", "RAD"):
    R = [run(s, seed) for seed in (0, 1, 2)]; e = [r[0].max() for r in R]
    print(f"{s:8s}   {e[0]:.3e} {e[1]:.3e} {e[2]:.3e}    {np.median(e):.3e}   {R[0][2]:.3e}             {R[0][3]:5.1f}")
    out[f"E_{s}"] = R[0][0]; out[f"X_{s}"] = R[0][1]
np.savez("../../numerical_results/chapter07/adaptive_sampling.npz", xt=xt.numpy().ravel(), **out)
