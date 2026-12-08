# Program 5.x: a nonlinear reaction-diffusion equation (Fisher-KPP),
#   u_t = u_xx + u(1 - u)  on [-10, 20] x [0, 3],
# with the exact travelling wave u = (1 + e^{(x - ct)/sqrt 6})^{-2}, c = 5/sqrt 6,
# as initial and boundary data.  Hard initial condition, soft boundary data;
# classical comparison: FTCS (explicit) with mesh ratio 0.4.
import math, numpy as np, torch
from pde_pinn import mlp, sobol, D, lap, train

a, b, T, c, s6 = -10.0, 20.0, 3.0, 5/math.sqrt(6), math.sqrt(6)
ex_np = lambda x, t: (1 + np.exp((x - c*t)/s6))**-2
ex = lambda x, t: (1 + torch.exp((x - c*t)/s6))**-2
X = sobol(4096, [a, 0], [b, T]); tb = torch.linspace(0, T, 61).reshape(-1, 1)
Xb = torch.cat([torch.cat([a + 0*tb, tb], 1), torch.cat([b + 0*tb, tb], 1)]); gb = ex(Xb[:, :1], Xb[:, 1:])
net = mlp(width=32, depth=3, seed=0)
u = lambda X: ex(X[:, :1], 0*X[:, 1:]) + X[:, 1:]/T*net(torch.cat([(X[:, :1] - 5)/15, X[:, 1:]/T], 1))
def loss():
    U = u(X); r = D(U, X, 1) - lap(U, X, dims=[0]) - U*(1 - U)
    return torch.mean(r**2) + torch.mean((u(Xb) - gb)**2)
h = train(net.parameters(), loss, adam=3000, lbfgs=1500)
xs = np.linspace(a, b, 301); E = 0.0
for tv in np.linspace(0, T, 31):
    G = torch.tensor(np.stack([xs, tv + 0*xs], 1))
    with torch.no_grad(): E = max(E, np.abs(u(G).numpy().ravel() - ex_np(xs, tv)).max())
G = torch.tensor(np.stack([xs, T + 0*xs], 1))
with torch.no_grad(): ET = np.abs(u(G).numpy().ravel() - ex_np(xs, T)).max()
print(f"PINN: final loss {h[-1]:.3e}, {len(h)} loss evaluations, max error {E:.3e}, at t = 3: {ET:.3e}")
print("FTCS:   h       k        steps    max error at t = 3")
for n in (150, 300, 600):
    hh = (b - a)/n; k = 0.4*hh*hh; m = int(math.ceil(T/k)); k = T/m
    x = np.linspace(a, b, n + 1); U = ex_np(x, 0.0)
    for j in range(m):
        U[1:-1] = U[1:-1] + k/hh**2*(U[2:] - 2*U[1:-1] + U[:-2]) + k*U[1:-1]*(1 - U[1:-1])
        U[0], U[-1] = ex_np(a, (j + 1)*k), ex_np(b, (j + 1)*k)
    print(f"      {hh:.3f}   {k:.6f}   {m:6d}    {np.abs(U - ex_np(x, T)).max():.3e}")
