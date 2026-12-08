# Program 4.22: reliability of PINN training.  Five network
# initialisations (seeds 0-4) for the decay problem, the Dirichlet BVP and
# the logistic equation (plain and causal), with computable a posteriori
# error bounds (residual-error bound, maximum principle) where they apply.
import math, numpy as np, torch
from multiprocessing import Pool
from ode_pinn import mlp, points, d, train, causal_loss, max_error

pi = math.pi
def resid(u, r_fn, a, b, n=2001):
    s = torch.linspace(a, b, n).reshape(-1, 1).requires_grad_(True)
    return s.detach().numpy().ravel(), r_fn(u, s).detach().numpy().ravel()

def decay(seed):
    net = mlp(width=32, depth=2, seed=seed); u = lambda s: 1 + s*net(s); t = points(0, 1, 64)
    r_fn = lambda u, s: d(u(s), s) + u(s)
    h = train(net.parameters(), lambda: torch.mean(r_fn(u, t)**2), adam=3000, lbfgs=500)
    s, r = resid(u, r_fn, 0, 1)
    # bound(t) = int_0^t exp(-(t - s)) |r(s)| ds by the trapezoidal recursion
    B, b, dt = 0.0, 0.0, s[1] - s[0]
    for k in range(1, len(s)):
        b = math.exp(-dt)*b + dt/2*(math.exp(-dt)*abs(r[k - 1]) + abs(r[k])); B = max(B, b)
    return h[-1], max_error(u, lambda s: torch.exp(-s), 0, 1), B

def bvp(seed):
    net = mlp(width=32, depth=2, seed=seed); u = lambda s: s + s*(1 - s)*net(s); x = points(0, 1, 51)
    r_fn = lambda u, s: -d(d(u(s), s), s) + u(s) - (pi**2 + 1)*torch.sin(pi*s) - s
    h = train(net.parameters(), lambda: torch.mean(r_fn(u, x)**2), adam=3000, lbfgs=1000)
    s, r = resid(u, r_fn, 0, 1)
    return h[-1], max_error(u, lambda s: torch.sin(pi*s) + s, 0, 1), np.abs(r).max()/8

def logistic(args):
    seed, mode = args; T = 10.0
    net = mlp(width=32, depth=2, seed=seed); u = lambda s: 0.1 + s*net(s/T); t = points(0, T, 100)
    r2 = lambda: (d(u(t), t) - u(t)*(1 - u(t)))**2
    if mode == "plain":
        train(net.parameters(), lambda: r2().mean(), adam=4000, lbfgs=1000)
    else:
        train(net.parameters(), lambda: causal_loss(r2(), 20, 10.0), adam=4000, lbfgs=0)
        train(net.parameters(), lambda: r2().mean(), adam=0, lbfgs=1000)
    return r2().mean().item(), max_error(u, lambda s: 1/(1 + 9*torch.exp(-s)), 0, T), math.nan

def job(a):
    torch.set_num_threads(1); kind, seed = a
    if kind == "decay": return decay(seed)
    if kind == "BVP": return bvp(seed)
    return logistic((seed, kind.split()[1]))

if __name__ == "__main__":
    kinds = ["decay", "BVP", "logistic plain", "logistic causal"]
    jobs = [(k, s) for k in kinds for s in range(5)]
    with Pool(8) as pool: res = pool.map(job, jobs, chunksize=1)
    print("problem           seed   final loss   max error   a posteriori bound")
    for (k, s), (L, e, B) in zip(jobs, res):
        print(f"{k:16s}   {s}    {L:.3e}    {e:.3e}   {'-' if math.isnan(B) else f'{B:.3e}'}")
    print("max error over seeds:  min       median    max")
    for k in kinds:
        e = sorted(r[1] for (kk, s), r in zip(jobs, res) if kk == k)
        print(f"{k:16s}      {e[0]:.3e} {e[2]:.3e} {e[4]:.3e}")
