# Program 3.19: a two-dimensional prototype.  -Laplace(u) = 2 pi^2 sin(pi x) sin(pi y)
# on the unit square, u = 0 on the boundary; exact u = sin(pi x) sin(pi y).
# Hard constraint u = x(1-x)y(1-y) N(x,y), 1024 scrambled Sobol points,
# Adam (2000 iterations) followed by L-BFGS.
import math, pathlib, numpy as np, torch
from scipy.stats import qmc
torch.set_default_dtype(torch.float64); torch.set_num_threads(1)
torch.manual_seed(0)
pi = math.pi
net = torch.nn.Sequential(torch.nn.Linear(2, 30), torch.nn.Tanh(),
                          torch.nn.Linear(30, 30), torch.nn.Tanh(),
                          torch.nn.Linear(30, 1))
def u(X):
    x, y = X[:, :1], X[:, 1:]
    return x*(1 - x)*y*(1 - y)*net(X)
f = lambda X: 2*pi**2*torch.sin(pi*X[:, :1])*torch.sin(pi*X[:, 1:])
exact = lambda X: torch.sin(pi*X[:, :1])*torch.sin(pi*X[:, 1:])

def laplacian(X):
    """sum of the second derivatives, one input direction at a time"""
    uX = u(X)
    g = torch.autograd.grad(uX.sum(), X, create_graph=True)[0]      # (N,2)
    uxx = torch.autograd.grad(g[:, 0].sum(), X, create_graph=True)[0][:, :1]
    uyy = torch.autograd.grad(g[:, 1].sum(), X, create_graph=True)[0][:, 1:]
    return uxx + uyy

X = torch.tensor(qmc.Sobol(d=2, scramble=True, seed=0).random(1024))
X.requires_grad_(True)
loss_fn = lambda: torch.mean((-laplacian(X) - f(X))**2)
hist = []
adam = torch.optim.Adam(net.parameters(), lr=1e-3)
for it in range(2000):
    adam.zero_grad(); L = loss_fn(); L.backward(); adam.step(); hist.append(L.item())
print(f"after 2000 Adam iterations: loss = {hist[-1]:.3e}")
lbfgs = torch.optim.LBFGS(net.parameters(), max_iter=500, history_size=50,
                          tolerance_grad=1e-12, tolerance_change=1e-15,
                          line_search_fn="strong_wolfe")
def closure():
    lbfgs.zero_grad(); L = loss_fn(); L.backward(); hist.append(L.item()); return L
lbfgs.step(closure)
print(f"after L-BFGS ({len(hist) - 2000} evaluations): loss = {hist[-1]:.3e}")
g = torch.linspace(0, 1, 101)
G = torch.stack(torch.meshgrid(g, g, indexing="ij"), -1).reshape(-1, 2)
with torch.no_grad():
    E = (u(G) - exact(G)).reshape(101, 101)
print(f"max error on a 101 x 101 grid = {E.abs().max().item():.3e}, "
      f"rel. L2 error = {(E.norm()/exact(G).norm()).item():.3e}")
Gt = G.clone().requires_grad_(True)
r = (-laplacian(Gt) - f(Gt)).detach()
print(f"rms residual on the grid = {torch.sqrt(torch.mean(r**2)).item():.3e}")
out = pathlib.Path(__file__).resolve().parents[2]/"numerical_results"/"chapter03"
np.savez(out/"poisson2d_data.npz", E=E.numpy(), hist=np.array(hist))

# for comparison: the standard five-point finite-difference scheme
import scipy.sparse as sp, scipy.sparse.linalg as spl
m = 300; h = 1/m; xs = np.arange(1, m)*h
T = sp.diags([-1.0, 2.0, -1.0], [-1, 0, 1], shape=(m - 1, m - 1))/h**2
A = (sp.kron(T, sp.eye(m - 1)) + sp.kron(sp.eye(m - 1), T)).tocsc()
XX, YY = np.meshgrid(xs, xs, indexing="ij")
U = spl.spsolve(A, (2*pi**2*np.sin(pi*XX)*np.sin(pi*YY)).ravel())
print(f"five-point finite differences, h = 1/{m}: max error = "
      f"{np.abs(U - (np.sin(pi*XX)*np.sin(pi*YY)).ravel()).max():.3e}")
