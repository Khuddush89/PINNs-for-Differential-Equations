# Program 5.5: the heat equation u_t = u_xx on [0,1] x [0, 0.2] with
# u(x,0) = sin(pi x) + sin(4 pi x), u(0,t) = u(1,t) = 0; exact solution
# exp(-pi^2 t) sin(pi x) + exp(-16 pi^2 t) sin(4 pi x).  Hard-constraint
# PINNs u = u0(x) + S phi(t) x(1-x) N(x, t/T) with two time factors phi
# and output scales S,
# against the explicit FTCS scheme (stable and unstable mesh ratios) and
# Crank-Nicolson.
import math, numpy as np, torch
from pde_pinn import mlp, grid, sobol, D, lap, train, max_error
from fd_pde import heat

pi, T = math.pi, 0.2
u0 = lambda x: torch.sin(pi*x) + torch.sin(4*pi*x)
exact = lambda X: torch.exp(-pi**2*X[:, 1:])*torch.sin(pi*X[:, :1]) \
                  + torch.exp(-16*pi**2*X[:, 1:])*torch.sin(4*pi*X[:, :1])
X = sobol(2048, [0, 0], [1, T]); Xt = grid(101, (0, 0), (1, T), interior=False)
xT = torch.linspace(0, 1, 101).reshape(-1, 1); XT = torch.cat([xT, T*torch.ones_like(xT)], 1)
variants = (("t/T", 1.0, lambda t: t/T), ("t/T", 10.0, lambda t: t/T),
            ("1 - exp(-16 pi^2 t)", 10.0, lambda t: 1 - torch.exp(-16*pi**2*t)))
print("time factor             S   final loss   max error   error at t = T   evaluations")
for name, S, phi in variants:
    net = mlp(width=32, depth=3, seed=0)
    u = lambda X, net=net, phi=phi, S=S: u0(X[:, :1]) + S*phi(X[:, 1:])*X[:, :1]*(1 - X[:, :1]) \
        *net(torch.cat([X[:, :1], X[:, 1:]/T], 1))
    res = lambda: D(u(X), X, 1) - lap(u(X), X, dims=[0])
    h = train(net.parameters(), lambda: torch.mean(res()**2), adam=2000, lbfgs=1000)
    with torch.no_grad(): eT = (u(XT) - exact(XT)).abs().max().item()
    print(f"{name:20s}  {S:3.0f}   {h[-1]:.3e}    {max_error(u, exact, Xt):.3e}   {eT:.3e}        {len(h)}")
ue = lambda x: np.exp(-pi**2*T)*np.sin(pi*x) + np.exp(-16*pi**2*T)*np.sin(4*pi*x)
u0n = lambda x: np.sin(pi*x) + np.sin(4*pi*x)
print(" scheme            nx    nt     r = k/h^2   error at t = 0.2")
for name, nx, nt, th in (("FTCS", 50, 1250, 0), ("FTCS", 50, 834, 0), ("FTCS", 50, 800, 0),
                         ("Crank-Nicolson", 50, 50, 0.5), ("Crank-Nicolson", 100, 100, 0.5),
                         ("Crank-Nicolson", 200, 200, 0.5)):
    x, U = heat(u0n, 1.0, T, nx, nt, th)
    print(f" {name:15s} {nx:4d}  {nt:5d}    {T/nt*nx*nx:.4f}     {np.abs(U - ue(x)).max():.3e}")
tt = torch.linspace(0, T, 41)
with torch.no_grad():
    xx = torch.linspace(0, 1, 101); G = torch.stack(torch.meshgrid(xx, tt, indexing="ij"), -1).reshape(-1, 2)
    np.savez("../../numerical_results/chapter05/heat_compare_data.npz", x=xx.numpy(), t=tt.numpy(),
             U=u(G).numpy().reshape(101, 41), E=(u(G) - exact(G)).numpy().reshape(101, 41), hist=np.array(h))
