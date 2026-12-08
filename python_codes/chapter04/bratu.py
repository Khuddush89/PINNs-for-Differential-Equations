# Program 4.12: the Bratu problem u'' + lam exp(u) = 0, u(0) = u(1) = 0,
# lam = 1, which has two solutions.  Exact solutions from the scalar
# equation theta = sqrt(2 lam) cosh(theta/4); PINNs started from the
# default initialisation and from a network pre-fitted to the upper solution;
# shooting with two different initial slopes.
import math, numpy as np, torch
from scipy.optimize import brentq
from ode_pinn import mlp, points, d, train
from classical import shoot

lam = 1.0
g = lambda th: th - math.sqrt(2*lam)*math.cosh(th/4)
thetas = [brentq(g, 0.1, 4.0), brentq(g, 4.0, 20.0)]
def exact(x, th):
    return -2*np.log(np.cosh((x - 0.5)*th/2)/np.cosh(th/4))
for k, th in enumerate(thetas):
    print(f"branch {k + 1}: theta = {th:.8f}, u(1/2) = {exact(0.5, th):.8f}, "
          f"u'(0) = {th*math.tanh(th/4):.8f}")

x = points(0, 1, 51)
xx = np.linspace(0, 1, 401)
out = {"x": xx}
for start in ("default", "pre-fitted"):
    net = mlp(width=32, depth=2, seed=0)
    u = lambda s: s*(1 - s)*net(s)
    if start == "pre-fitted":        # fit u to the upper solution before training
        target = torch.tensor(exact(x.detach().numpy(), thetas[1]))
        train(net.parameters(), lambda: torch.mean((u(x) - target)**2), adam=3000, lbfgs=500)
    loss = lambda: torch.mean((d(d(u(x), x), x) + lam*torch.exp(u(x)))**2)
    hist = train(net.parameters(), loss, adam=4000, lbfgs=1000)
    with torch.no_grad():
        U = u(torch.tensor(xx).reshape(-1, 1)).numpy().ravel()
    errs = [np.abs(U - exact(xx, th)).max() for th in thetas]
    k = int(np.argmin(errs))
    print(f"PINN, {start:10s}: loss {hist[-1]:.3e}, u(1/2) = {U[200]:.6f}, "
          f"branch {k + 1}, error {errs[k]:.3e}")
    out["pinn_" + start.split("-")[0]] = U
for s0 in (0.5, 10.0):
    xs, U, s, it = shoot(lambda x, u, v: -lam*math.exp(u), 0, 1, 0, 0, s0, s0 + 0.1, n=200)
    errs = [np.abs(U - exact(xs, th)).max() for th in thetas]
    k = int(np.argmin(errs))
    print(f"shooting, slope {s0:4.1f}: u'(0) = {s:.8f}, {it} secant steps, "
          f"branch {k + 1}, error {errs[k]:.3e}")
np.savez("../../numerical_results/chapter04/bratu_data.npz", **out)
