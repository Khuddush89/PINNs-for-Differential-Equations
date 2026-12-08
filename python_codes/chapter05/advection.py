# Program 5.6: the advection equation u_t + beta u_x = 0 on [0, 2 pi) x [0, 1],
# periodic in x, u(x,0) = sin x; exact u = sin(x - beta t).  PINNs with a
# soft initial condition and soft periodicity (as in the literature) and
# with a hard initial condition and periodic input features, for
# beta = 1, 10, 30, against upwind and Lax-Wendroff.
import math, numpy as np, torch
from pde_pinn import mlp, grid, sobol, D, train, rel_l2
from fd_pde import advect

pi = math.pi
X = sobol(2048, [0, 0], [2*pi, 1]); Xt = grid(101, (0, 0), (2*pi, 1), interior=False)
x0 = torch.linspace(0, 2*pi, 129)[:-1].reshape(-1, 1); t0 = torch.zeros_like(x0)
X0 = torch.cat([x0, t0], 1); tb = torch.linspace(0, 1, 65).reshape(-1, 1)
XL, XR = torch.cat([0*tb, tb], 1), torch.cat([2*pi + 0*tb, tb], 1)
print("  beta   variant      final loss   rel. L2 error")
out = {}
for beta in (1.0, 10.0, 30.0):
    ex = lambda X: torch.sin(X[:, :1] - beta*X[:, 1:])
    for variant in ("soft", "hard"):
        if variant == "soft":
            net = mlp(width=32, depth=3, seed=0)
            u = lambda X, net=net: net(torch.cat([X[:, :1]/pi - 1, X[:, 1:]], 1))
            loss = lambda: torch.mean((D(u(X), X, 1) + beta*D(u(X), X, 0))**2) \
                + torch.mean((u(X0) - torch.sin(x0))**2) + torch.mean((u(XL) - u(XR))**2)
        else:
            net = mlp(n_in=3, width=32, depth=3, seed=0)
            u = lambda X, net=net: torch.sin(X[:, :1]) + X[:, 1:]*net(
                torch.cat([torch.cos(X[:, :1]), torch.sin(X[:, :1]), X[:, 1:]], 1))
            loss = lambda: torch.mean((D(u(X), X, 1) + beta*D(u(X), X, 0))**2)
        h = train(net.parameters(), loss, adam=2000, lbfgs=1000)
        e = rel_l2(u, ex, Xt); out[f"{variant}{int(beta)}"] = e
        print(f"  {beta:4.0f}   {variant:10s}   {h[-1]:.3e}    {e:.3e}")
        if beta == 30.0:
            with torch.no_grad(): out[f"U_{variant}"] = u(Xt).numpy().reshape(101, 101)
# time marching for beta = 30: ten windows of length 0.1, each a hard-IC
# PINN started from the previous window's solution at the window start
beta, L = 30.0, 0.1
feat = lambda X, tk: torch.cat([torch.cos(X[:, :1]), torch.sin(X[:, :1]), (X[:, 1:] - tk)/L], 1)
uprev = lambda X: torch.sin(X[:, :1]); wins = []
for k in range(10):
    tk = k*L; Xk = sobol(512, [0, tk], [2*pi, tk + L], seed=k)
    xs = Xk[:, :1].detach().clone().requires_grad_(True)
    G = uprev(torch.cat([xs, tk + 0*xs], 1)); Gx = torch.autograd.grad(G.sum(), xs)[0].detach()
    G = G.detach(); net = mlp(n_in=3, width=32, depth=3, seed=0)
    uk = lambda X, net=net, tk=tk: (X[:, 1:] - tk)*net(feat(X, tk))
    loss = lambda: torch.mean((D(uk(Xk), Xk, 1) + beta*(D(uk(Xk), Xk, 0) + Gx))**2)
    h = train(net.parameters(), loss, adam=1000, lbfgs=500)
    uprev = lambda X, up=uprev, uk=uk, tk=tk: up(torch.cat([X[:, :1], tk + 0*X[:, 1:]], 1)) + uk(X)
    wins.append(uprev)
def umarch(X):   # evaluate the marched solution window by window
    k = torch.clamp((X[:, 1]/L).floor().long(), max=9); out = torch.empty(X.shape[0], 1)
    for j in range(10):
        m = k == j
        if m.any(): out[m] = wins[j](X[m])
    return out
e = rel_l2(umarch, lambda X: torch.sin(X[:, :1] - beta*X[:, 1:]), Xt)
with torch.no_grad(): out["U_march"] = umarch(Xt).numpy().reshape(101, 101)
print(f"    30   marching     {h[-1]:.3e}    {e:.3e}   (10 windows; loss of the last)")
print("  beta   scheme          nx    Courant   rel. L2 error at t = 1")
for beta in (1.0, 10.0, 30.0):
    for scheme in ("upwind", "Lax-Wendroff"):
        nx = 200; nt = int(math.ceil(beta*nx/(2*pi)/0.8))
        x, U = advect(np.sin, beta, 1.0, nx, nt, "upwind" if scheme == "upwind" else "lw")
        ue = np.sin(x - beta); c = beta*(1/nt)/(2*pi/nx)
        print(f"  {beta:4.0f}   {scheme:13s}  {nx:4d}    {c:.3f}     "
              f"{np.linalg.norm(U - ue)/np.linalg.norm(ue):.3e}")
np.savez("../../numerical_results/chapter05/advection_data.npz",
         **{k: v for k, v in out.items() if k.startswith("U_")})
