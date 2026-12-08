# Program 5.x: the free Schroedinger equation i h_t + h_xx/2 = 0 on
# [-8, 8] x [0, 2] with the spreading Gaussian packet
#   h = (1 + i t)^{-1/2} exp(-x^2 / (2 (1 + i t)))
# as initial and boundary data.  PINN (two outputs, hard initial
# condition, soft boundary data) against Crank-Nicolson.
import math, numpy as np, torch
import scipy.sparse as sp, scipy.sparse.linalg as spla
from pde_pinn import mlp, sobol, D, lap, train

a, b, T = -8.0, 8.0, 2.0
ex_np = lambda x, t: (1 + 1j*t)**-0.5*np.exp(-x**2/(2*(1 + 1j*t)))
def ex(X):
    z = ex_np(X[:, :1].detach().numpy(), X[:, 1:].detach().numpy())
    return torch.tensor(z.real), torch.tensor(z.imag)
X = sobol(4096, [a, 0], [b, T]); tb = torch.linspace(0, T, 81).reshape(-1, 1)
Xb = torch.cat([torch.cat([a + 0*tb, tb], 1), torch.cat([b + 0*tb, tb], 1)]); pb, qb = ex(Xb)
h0 = lambda X: (torch.exp(-X[:, :1]**2/2), 0*X[:, :1])   # initial data, differentiable in x
net = mlp(n_out=2, width=40, depth=3, seed=0)
def h(X):
    p0, q0 = h0(X); N = net(torch.cat([X[:, :1]/8, X[:, 1:]/T], 1))
    return p0 + X[:, 1:]*N[:, :1], q0 + X[:, 1:]*N[:, 1:]
def loss():
    p, q = h(X)
    rp = -D(q, X, 1) + 0.5*lap(p, X, dims=[0]); rq = D(p, X, 1) + 0.5*lap(q, X, dims=[0])
    P, Q = h(Xb)
    return torch.mean(rp**2 + rq**2) + torch.mean((P - pb)**2 + (Q - qb)**2)
hist = train(net.parameters(), loss, adam=3000, lbfgs=1500)
xs = np.linspace(a, b, 321); G = torch.tensor(np.stack([xs, T + 0*xs], 1))
with torch.no_grad(): p, q = h(G)
E = np.abs(p.numpy().ravel() + 1j*q.numpy().ravel() - ex_np(xs, T)).max()
print(f"PINN: final loss {hist[-1]:.3e}, {len(hist)} loss evaluations, max error at t = 2: {E:.3e}")
print("Crank-Nicolson:   h       k      max error at t = 2")
for n, m in ((160, 20), (320, 40), (640, 80)):
    hh = (b - a)/n; k = T/m; x = np.linspace(a, b, n + 1); xi = x[1:-1]
    L = sp.diags([1.0, -2.0, 1.0], [-1, 0, 1], (n - 1, n - 1))/hh**2
    A = (sp.eye(n - 1) - 0.25j*k*L).tocsc(); B = sp.eye(n - 1) + 0.25j*k*L; lu = spla.splu(A)
    U = ex_np(xi, 0.0)
    for j in range(m):
        r = B@U; t0, t1 = j*k, (j + 1)*k
        bc = 0.25j*k/hh**2*(ex_np(np.array([a, b]), t0) + ex_np(np.array([a, b]), t1))
        r[0] += bc[0]; r[-1] += bc[1]; U = lu.solve(r)
    print(f"                 {hh:.3f}   {k:.3f}   {np.abs(U - ex_np(xi, T)).max():.3e}")
