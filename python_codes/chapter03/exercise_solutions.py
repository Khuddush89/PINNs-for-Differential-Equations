"""Numerical answers to the exercises of Chapter 3 (used in the text and
in the solutions manual).  Run:  python3 exercise_solutions.py"""
import math
import numpy as np
import torch
from poisson1d import train_poisson, errors
import pinn_ode
torch.set_default_dtype(torch.float64); torch.set_num_threads(1)
pi = math.pi

print("Level A")
s = math.tanh(1.0); N = -0.5*s - 0.5; dN = -0.5*2*(1 - s*s)
u = 1 + 0.5*N; du = N + 0.5*dN
print(f"A1: N = {N:.6f}, N' = {dN:.6f}, u = {u:.6f}, u' = {du:.6f}, r = {du + u:.6f}")
print(f"A2: {50*3 + 2*50*51 + 51}, {40*4 + 40*41 + 41}")
print(f"A3: r(0.5,0.5) = {-1 + 0.75*pi**2:.6f}")
r = np.array([8 - pi**2*math.sin(pi*x) for x in (0.25, 0.5, 0.75)])
print(f"A4: residuals {r.round(6)}, L_r = {np.mean(r**2):.6f}")
print("A7: points", [((p - 0.5)/3, (q - 0.5)/3) for p, q in zip((3, 1, 2), (2, 3, 1))])
r = np.array([1, 1, 2, 4.0]); p1 = r/r.mean() + 1; p2 = r**2
print(f"A9: k=c=1: {(p1/p1.sum()).round(6)};  k=2,c=0: {(p2/p2.sum()).round(6)}")
print(f"A10: N >= {math.ceil(0.557540**2/1e-4)}")
print(f"A11: L_d = {(math.exp(-1) - 0.4)**2/2:.4e}")
s = math.tanh(0.5)
print(f"A12: u''(0) = {-2*1*4*s*(1 - s*s):.6f}")

print("Level B")
print(f"B2: lam = 1: a = {1/1.1:.6f}, u(1) = {0.4/1.1:.6f}")
print(f"B4: max e = {0.01/pi**2:.6f}, bound = {0.01/8:.6f}")
print(f"B5: phi(1/3,1/3) = {1/27:.6f}")
print(f"B7: q = ln 2 = {math.log(2):.6f}")
print(f"B12: r(0.5,0) = {pi**2 - 1:.6f}")

print("Level C")
# C3: ODE PINN of pinn_ode.py with the hard constraint u = 1 + t N(t)
torch.manual_seed(0)
net = torch.nn.Sequential(torch.nn.Linear(1, 20), torch.nn.Tanh(),
                          torch.nn.Linear(20, 20), torch.nn.Tanh(),
                          torch.nn.Linear(20, 1))
U = lambda t: 1 + t*net(t)
t = torch.linspace(0, 2, 32).reshape(-1, 1).requires_grad_(True)
opt = torch.optim.Adam(net.parameters(), lr=1e-3)
for it in range(5000):
    ut = U(t); dut = torch.autograd.grad(ut.sum(), t, create_graph=True)[0]
    loss = torch.mean((dut + ut)**2)
    opt.zero_grad(); loss.backward(); opt.step()
tt = torch.linspace(0, 2, 2001).reshape(-1, 1)
with torch.no_grad():
    e_hard = (U(tt) - torch.exp(-tt)).abs().max().item()
net_s, _ = pinn_ode.train()
with torch.no_grad():
    e_soft = (net_s(tt) - torch.exp(-tt)).abs().max().item()
print(f"C3: max error hard = {e_hard:.3e}, soft (pinn_ode.py) = {e_soft:.3e}")

# C4: soft boundary weight lam = 10
u, h = train_poisson(hard=False, lam_b=10.0)
with torch.no_grad():
    bnd = max(abs(u(torch.tensor([[0.0]])).item()), abs(u(torch.tensor([[1.0]])).item()))
print(f"C4: lam = 10: loss = {h[-1]:.3e}, |u| at boundary = {bnd:.3e}, "
      f"max error = {errors(u)[1]:.3e}")

# C5: RAR (add the 4 candidates of largest residual every 1000 iterations)
import adaptive_sampling as ad
def rar(N0=16, m=4, rounds=5, iters=1000, seed=0):
    torch.manual_seed(seed)
    net = torch.nn.Sequential(torch.nn.Linear(1, 30), torch.nn.Tanh(),
                              torch.nn.Linear(30, 30), torch.nn.Tanh(),
                              torch.nn.Linear(30, 1))
    uu = lambda x: ad.g(x) + x*(1 - x)*net(x)
    xc = (torch.arange(1, N0 + 1)/(N0 + 1)).reshape(-1, 1)
    cand = torch.linspace(0, 1, 1001)[1:-1].reshape(-1, 1)
    opt = torch.optim.Adam(net.parameters(), lr=2e-3)
    for r in range(rounds + 1):
        for it in range(iters):
            L = torch.mean(ad.residual(uu, xc)**2)
            opt.zero_grad(); L.backward(); opt.step()
        if r < rounds:
            res = ad.residual(uu, cand).detach().abs().ravel()
            xc = torch.cat([xc, cand[torch.topk(res, m).indices]])
    xt = torch.linspace(0, 1, 2001).reshape(-1, 1)
    with torch.no_grad():
        err = (uu(xt) - ad.u_ex(xt)).abs().max().item()
    return err, xc[N0:]
e_rar, added = rar()
e_rad, _, _ = ad.run(36, True)
e_uni, _, _ = ad.run(36, False)
print(f"C5: N = 16 + 5 x 4 = 36: max error RAR = {e_rar:.3e}, RAD(36) = {e_rad:.3e}, "
      f"uniform(36) = {e_uni:.3e}")
print("    RAR added points:", " ".join(f"{v:.3f}" for v in added.ravel().tolist()))

# C6: heat equation with hard initial and boundary conditions
torch.manual_seed(0)
net = torch.nn.Sequential(torch.nn.Linear(2, 20), torch.nn.Tanh(),
                          torch.nn.Linear(20, 20), torch.nn.Tanh(),
                          torch.nn.Linear(20, 20), torch.nn.Tanh(),
                          torch.nn.Linear(20, 1))
from scipy.stats import qmc
P = torch.tensor(qmc.LatinHypercube(d=2, seed=0).random(1000))
xr = P[:, :1].clone().requires_grad_(True); tr = (0.5*P[:, 1:]).clone().requires_grad_(True)
Uh = lambda x, t: torch.sin(pi*x) + t*x*(1 - x)*net(torch.cat([x, t], 1))
def lossf():
    w = Uh(xr, tr)
    wt = torch.autograd.grad(w.sum(), tr, create_graph=True)[0]
    wx = torch.autograd.grad(w.sum(), xr, create_graph=True)[0]
    wxx = torch.autograd.grad(wx.sum(), xr, create_graph=True)[0]
    return torch.mean((wt - wxx)**2)
opt = torch.optim.Adam(net.parameters(), lr=1e-3)
for it in range(5000):
    L = lossf(); opt.zero_grad(); L.backward(); opt.step()
lb = torch.optim.LBFGS(net.parameters(), max_iter=1000, history_size=50,
                       tolerance_grad=1e-12, tolerance_change=1e-15,
                       line_search_fn="strong_wolfe")
def cl():
    lb.zero_grad(); L = lossf(); L.backward(); return L
lb.step(cl)
xs = torch.linspace(0, 1, 201).reshape(-1, 1)
out = []
with torch.no_grad():
    for s in (0.0, 0.1, 0.25, 0.5):
        ts = torch.full_like(xs, s)
        out.append((Uh(xs, ts) - torch.exp(-pi**2*ts)*torch.sin(pi*xs)).abs().max().item())
print(f"C6: hard heat PINN, loss = {lossf().item():.3e}, max errors at t = 0, 0.1, "
      f"0.25, 0.5: " + ", ".join(f"{e:.2e}" for e in out))

# C7: k = 4 with tanh, Adam (lr 1e-3, 3000 its) followed by L-BFGS
torch.manual_seed(0)
from poisson1d import mlp
k = 4; net = mlp(20, 2, torch.nn.Tanh); uu = lambda x: x*(1 - x)*net(x)
x = (torch.arange(1, 129)/129).reshape(-1, 1).requires_grad_(True)
def lk():
    v = uu(x); dv = torch.autograd.grad(v.sum(), x, create_graph=True)[0]
    d2 = torch.autograd.grad(dv.sum(), x, create_graph=True)[0]
    return torch.mean((-d2 - (k*pi)**2*torch.sin(k*pi*x))**2)
opt = torch.optim.Adam(net.parameters(), lr=1e-3)
for it in range(3000):
    L = lk(); opt.zero_grad(); L.backward(); opt.step()
La = L.item()
lb = torch.optim.LBFGS(net.parameters(), max_iter=2000, history_size=50,
                       tolerance_grad=1e-12, tolerance_change=1e-15,
                       line_search_fn="strong_wolfe")
def cl2():
    lb.zero_grad(); L = lk(); L.backward(); return L
lb.step(cl2)
print(f"C7: k = 4, loss after Adam = {La:.3e}, after L-BFGS = {lk().item():.3e}, "
      f"rel. L2 error = {errors(uu, 4)[0]:.3e}")
