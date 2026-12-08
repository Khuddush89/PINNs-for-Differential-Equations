# Program 5.10: the viscous Burgers equation u_t + u u_x = nu u_xx on
# [-1,1] x [0,1], nu = 0.01/pi, u(x,0) = -sin(pi x), u(+-1,t) = 0 (the
# benchmark of Raissi et al.).  Hard-constraint PINN against the exact
# Cole-Hopf solution and a method-of-lines finite-difference solver
# (central differences in x, RK4 in time).
import math, numpy as np, torch
from pde_pinn import mlp, sobol, D, lap, train
from fd_pde import burgers_exact

pi, nu = math.pi, 0.01/math.pi
x = np.linspace(-1, 1, 201); ts = np.linspace(0, 1, 51)
Uex = np.stack([burgers_exact(x, t, nu) for t in ts], 1)        # 201 x 51 reference
X = sobol(4096, [-1, 0], [1, 1])
net = mlp(width=32, depth=4, seed=0)
u = lambda X: -torch.sin(pi*X[:, :1]) + X[:, 1:]*(1 - X[:, :1]**2)*net(X)
def loss():
    U = u(X); return torch.mean((D(U, X, 1) + U*D(U, X, 0) - nu*lap(U, X, dims=[0]))**2)
h = train(net.parameters(), loss, adam=3000, lbfgs=2000)
G = torch.tensor(np.stack(np.meshgrid(x, ts, indexing="ij"), -1).reshape(-1, 2))
with torch.no_grad(): Up = u(G).numpy().reshape(201, 51)
E = Up - Uex
print(f"PINN: final loss {h[-1]:.3e}, {len(h)} loss evaluations")
print(f"      rel. L2 error {np.linalg.norm(E)/np.linalg.norm(Uex):.3e}, max error {np.abs(E).max():.3e}")
for t in (0.25, 0.5, 1.0):
    j = int(round(50*t)); print(f"      t = {t:4.2f}: max error {np.abs(E[:, j]).max():.3e}")

def fd(n):
    """Central differences on n intervals, RK4 in time; returns u(x, 1)."""
    hx = 2/n; xg = np.linspace(-1, 1, n + 1); v = -np.sin(pi*xg)
    k = min(0.25*hx, 0.5*hx*hx/nu); m = int(math.ceil(1/k)); k = 1/m
    def F(v):
        w = np.zeros_like(v)
        w[1:-1] = -v[1:-1]*(v[2:] - v[:-2])/(2*hx) + nu*(v[2:] - 2*v[1:-1] + v[:-2])/hx**2
        return w
    for _ in range(m):
        a = F(v); b = F(v + k/2*a); c = F(v + k/2*b); d = F(v + k*c)
        v = v + k/6*(a + 2*b + 2*c + d)
    return xg, v, m
print("finite differences (central, RK4):   n     steps    max error at t = 1")
for n in (200, 400, 800, 1600):
    xg, v, m = fd(n)
    print(f"                                  {n:5d}   {m:6d}     "
          f"{np.abs(v - burgers_exact(xg, 1.0, nu)).max():.3e}")
np.savez("../../numerical_results/chapter05/burgers_data.npz", x=x, t=ts, U=Up, Uex=Uex)
