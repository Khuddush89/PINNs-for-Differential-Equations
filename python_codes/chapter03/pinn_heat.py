# Program 3.21: a time-dependent PDE with all loss terms imposed softly.
#   u_t = u_xx,  0 < x < 1,  0 < t <= 0.5,
#   u(x,0) = sin(pi x),  u(0,t) = u(1,t) = 0;  exact u = exp(-pi^2 t) sin(pi x).
# Interior points by Latin hypercube sampling; Adam then L-BFGS.
import math, pathlib, numpy as np, torch
from scipy.stats import qmc
torch.set_default_dtype(torch.float64); torch.set_num_threads(1)
torch.manual_seed(0)
T = 0.5
net = torch.nn.Sequential(torch.nn.Linear(2, 20), torch.nn.Tanh(),
                          torch.nn.Linear(20, 20), torch.nn.Tanh(),
                          torch.nn.Linear(20, 20), torch.nn.Tanh(),
                          torch.nn.Linear(20, 1))
u = lambda x, t: net(torch.cat([x, t], dim=1))
exact = lambda x, t: torch.exp(-math.pi**2*t)*torch.sin(math.pi*x)

# collocation sets: 1000 interior (LHS), 64 initial, 2 x 64 boundary points
P = torch.tensor(qmc.LatinHypercube(d=2, seed=0).random(1000))
xr = P[:, :1].clone().requires_grad_(True)
tr = (T*P[:, 1:]).clone().requires_grad_(True)
x0 = torch.linspace(0, 1, 64).reshape(-1, 1); t0 = torch.zeros_like(x0)
tb = torch.linspace(0, T, 64).reshape(-1, 1)
lam_ic, lam_bc = 1.0, 1.0                     # loss weights

def losses():
    ur = u(xr, tr)
    ut = torch.autograd.grad(ur.sum(), tr, create_graph=True)[0]
    ux = torch.autograd.grad(ur.sum(), xr, create_graph=True)[0]
    uxx = torch.autograd.grad(ux.sum(), xr, create_graph=True)[0]
    L_r = torch.mean((ut - uxx)**2)
    L_ic = torch.mean((u(x0, t0) - torch.sin(math.pi*x0))**2)
    L_bc = torch.mean(u(torch.zeros_like(tb), tb)**2) + \
           torch.mean(u(torch.ones_like(tb), tb)**2)
    return L_r, L_ic, L_bc

def total():
    L_r, L_ic, L_bc = losses()
    return L_r + lam_ic*L_ic + lam_bc*L_bc

hist = []
adam = torch.optim.Adam(net.parameters(), lr=1e-3)
for it in range(1, 5001):
    adam.zero_grad(); L = total(); L.backward(); adam.step()
    hist.append([v.item() for v in losses()])
    if it in (1, 1000, 5000):
        print(f"Adam {it:4d}: L_r = {hist[-1][0]:.3e}, L_ic = {hist[-1][1]:.3e},"
              f" L_bc = {hist[-1][2]:.3e}")
lbfgs = torch.optim.LBFGS(net.parameters(), max_iter=1000, history_size=50,
                          tolerance_grad=1e-12, tolerance_change=1e-15,
                          line_search_fn="strong_wolfe")
def closure():
    lbfgs.zero_grad(); L = total(); L.backward()
    hist.append([v.item() for v in losses()]); return L
lbfgs.step(closure)
print(f"L-BFGS   : L_r = {hist[-1][0]:.3e}, L_ic = {hist[-1][1]:.3e},"
      f" L_bc = {hist[-1][2]:.3e}")
print("    t     max_x |error|   rel. L2 error in x")
xs = torch.linspace(0, 1, 201).reshape(-1, 1)
with torch.no_grad():
    for s in (0.0, 0.1, 0.25, 0.5):
        ts = torch.full_like(xs, s)
        e = u(xs, ts) - exact(xs, ts)
        rel = torch.linalg.norm(e)/torch.linalg.norm(exact(xs, ts))
        print(f"  {s:4.2f}     {e.abs().max().item():.3e}       {rel.item():.3e}")
    X, Tt = torch.meshgrid(torch.linspace(0, 1, 101), torch.linspace(0, T, 101),
                           indexing="ij")
    E = (u(X.reshape(-1, 1), Tt.reshape(-1, 1)) -
         exact(X.reshape(-1, 1), Tt.reshape(-1, 1))).reshape(101, 101)
out = pathlib.Path(__file__).resolve().parents[2]/"numerical_results"/"chapter03"
np.savez(out/"heat_data.npz", hist=np.array(hist), E=E.numpy(),
         pts=np.column_stack([xr.detach().numpy(), tr.detach().numpy()]))
