# Program 3.17: checking the a posteriori error bounds of Sec. 3.7 on
# trained PINNs.  (a) Poisson: -e'' = r, e(0) = e(1) = 0 gives
#   ||e|| <= ||r||/pi^2,  ||e'|| <= ||r||/pi,  max|e| <= max|r|/8.
# (b) ODE u' = -u: e' + e = r gives
#   |e(t)| <= exp(-t)|e(0)| + int_0^t exp(-(t-s)) |r(s)| ds.
import math, numpy as np, torch
from poisson1d import train_poisson
import pinn_ode

def l2(v, x):                      # L2 norm on the grid x (trapezoidal rule)
    return math.sqrt(np.trapezoid(v**2, x))

if __name__ == "__main__":
    x = torch.linspace(0, 1, 4001).reshape(-1, 1).requires_grad_(True)
    xs = x.detach().numpy().ravel()
    print("(a) Poisson, hard constraints, width 20, depth 2")
    print("  N  train loss ||r||^2   ||e||     ||r||/pi^2 ||e'||    "
          "||r||/pi  max|e|    max|r|/8")
    for n in (4, 8, 16, 64):
        u, h = train_poisson(n_col=n)
        ux = u(x)
        du = torch.autograd.grad(ux.sum(), x, create_graph=True)[0]
        d2u = torch.autograd.grad(du.sum(), x)[0]
        r = (-d2u - math.pi**2*torch.sin(math.pi*x)).detach().numpy().ravel()
        e = (ux - torch.sin(math.pi*x)).detach().numpy().ravel()
        de = (du - math.pi*torch.cos(math.pi*x)).detach().numpy().ravel()
        nr = l2(r, xs)
        print(f"  {n:<2d} {h[-1]:.3e}  {nr**2:.3e} {l2(e, xs):.3e} "
              f"{nr/math.pi**2:.3e}  {l2(de, xs):.3e} {nr/math.pi:.3e} "
              f"{np.abs(e).max():.3e} {np.abs(r).max()/8:.3e}")
    print("(b) ODE u' = -u on [0,2], network of pinn_ode.py")
    net, _ = pinn_ode.train()
    t = torch.linspace(0, 2, 4001).reshape(-1, 1).requires_grad_(True)
    ut = net(t)
    dut = torch.autograd.grad(ut.sum(), t)[0]
    r = (dut + ut).detach().numpy().ravel()
    e = (ut - torch.exp(-t)).detach().numpy().ravel()
    ts = t.detach().numpy().ravel()
    g = np.exp(ts)*np.abs(r)       # running integral of exp(s)|r(s)|
    I = np.concatenate([[0], np.cumsum((g[1:] + g[:-1])/2*np.diff(ts))])
    bound = np.exp(-ts)*(abs(e[0]) + I)
    crude = math.exp(2)*(abs(e[0]) + np.trapezoid(np.abs(r), ts))
    print(f"  max|e| = {np.abs(e).max():.3e},  min of bound - |e| = "
          f"{(bound - np.abs(e)).min():.3e}")
    print(f"  max of sharp bound = {bound.max():.3e},  crude Gronwall bound "
          f"(L = 1) = {crude:.3e}")
