# Program 5.7: the wave equation u_tt = u_xx on [0,1], u = 0 at both ends,
# u(x,0) = sin(pi x) + 0.5 sin(3 pi x), u_t(x,0) = 0 (standing waves; exact
# solution cos(pi t) sin(pi x) + 0.5 cos(3 pi t) sin(3 pi x)), for the final
# times T = 1 and T = 4.  Hard-constraint PINN against the leapfrog scheme.
import math, numpy as np, torch
from pde_pinn import mlp, grid, sobol, D, lap, train, max_error
from fd_pde import wave

pi = math.pi
u0 = lambda x: torch.sin(pi*x) + 0.5*torch.sin(3*pi*x)
exact = lambda X: torch.cos(pi*X[:, 1:])*torch.sin(pi*X[:, :1]) \
                  + 0.5*torch.cos(3*pi*X[:, 1:])*torch.sin(3*pi*X[:, :1])
out = {}
for T in (1.0, 4.0):
    X = sobol(int(2048*T), [0, 0], [1, T]); Xt = grid(101, (0, 0), (1, T), interior=False)
    net = mlp(width=40, depth=3, seed=0)
    u = lambda X, net=net, T=T: u0(X[:, :1]) + (X[:, 1:]/T)**2*X[:, :1]*(1 - X[:, :1]) \
        *net(torch.cat([X[:, :1], X[:, 1:]/T], 1))
    def loss():
        U = u(X); return torch.mean((D(D(U, X, 1), X, 1) - lap(U, X, dims=[0]))**2)
    h = train(net.parameters(), loss, adam=3000, lbfgs=1500)
    print(f"PINN, T = {T:.0f}: final loss {h[-1]:.3e}, max error {max_error(u, exact, Xt):.3e}")
    with torch.no_grad(): out[f"E{int(T)}"] = (u(Xt) - exact(Xt)).numpy().reshape(101, 101)
ue = lambda x, T: np.cos(pi*T)*np.sin(pi*x) + 0.5*np.cos(3*pi*T)*np.sin(3*pi*x)
v0 = lambda x: 0*x; u0n = lambda x: np.sin(pi*x) + 0.5*np.sin(3*pi*x)
print(" T    nx     nt    Courant   leapfrog error at T")
for T in (1.0, 4.0):
    for nx, nt in ((50, 100), (100, 200), (200, 400), (100, 100)):
        nt = nt*int(T); x, U = wave(u0n, v0, 1.0, T, nx, nt)
        print(f" {T:.0f}  {nx:4d}  {nt:5d}    {T/nt*nx:.4f}    {np.abs(U - ue(x, T)).max():.3e}")
np.savez("../../numerical_results/chapter05/wave_data.npz", **out)
