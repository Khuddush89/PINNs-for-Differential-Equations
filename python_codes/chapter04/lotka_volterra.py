# Program 4.13: the Lotka-Volterra system x' = a x - b x y, y' = d x y - c y
# with a = c = 1, b = d = 0.5, x(0) = y(0) = 1 on [0, 10].  One network
# with two outputs and hard initial conditions; reference by RK4 with
# 10^4 steps; plain and causal training; check of the invariant V = d x - c ln x + b y - a ln y.
import numpy as np, torch
from ode_pinn import mlp, points, d, train, causal_loss
from classical import rk4

a, b, c, dd, T = 1.0, 0.5, 1.0, 0.5, 10.0
F = lambda t, z: np.array([a*z[0] - b*z[0]*z[1], dd*z[0]*z[1] - c*z[1]])
tr, Zr = rk4(F, 0, [1.0, 1.0], T, 10000)          # reference
V = lambda x, y: dd*x - c*np.log(x) + b*y - a*np.log(y)
V0 = V(1.0, 1.0)

t = points(0, T, 200)
results = {}
for mode in ("plain", "causal"):
    net = mlp(n_out=2, width=32, depth=3, seed=0)
    z = lambda s: torch.ones(1, 2) + s*net(s/T)
    def r2():
        Z = z(t); x, y = Z[:, :1], Z[:, 1:]
        return (d(x, t) - (a*x - b*x*y))**2 + (d(y, t) - (dd*x*y - c*y))**2
    if mode == "plain":
        hist = train(net.parameters(), lambda: r2().mean(), adam=5000, lbfgs=2000)
    else:   # causal weights (20 chunks, eps = 10) for Adam, then L-BFGS
        hist = train(net.parameters(), lambda: causal_loss(r2(), 20, 10.0),
                     adam=5000, lbfgs=0)
        hist += train(net.parameters(), lambda: r2().mean(), adam=0, lbfgs=2000)
    with torch.no_grad():
        Z = z(torch.tensor(tr).reshape(-1, 1)).numpy()
    ex, ey = np.abs(Z[:, 0] - Zr[:, 0]).max(), np.abs(Z[:, 1] - Zr[:, 1]).max()
    print(f"PINN, {mode:6s}: final loss {r2().mean().item():.3e}, "
          f"max error x {ex:.3e}, y {ey:.3e}")
    results[mode] = Z
Z = results["causal"]
print(f"causal PINN: max deviation of the invariant {np.abs(V(Z[:, 0], Z[:, 1]) - V0).max():.3e}")
for n in (50, 100, 200, 400):
    tg, Zg = rk4(F, 0, [1.0, 1.0], T, n)
    e = np.abs(Zg - Zr[::10000//n]).max()
    print(f"RK4, {n:3d} steps: max error {e:.3e}, invariant deviation "
          f"{np.abs(V(Zg[:, 0], Zg[:, 1]) - V0).max():.3e}")
print("causal PINN against the reference:")
print("   t      x_PINN    x_ref     y_PINN    y_ref")
for s in (2.5, 5.0, 7.5, 10.0):
    i = int(s*1000)
    print(f"  {s:4.1f}   {Z[i, 0]:.5f}   {Zr[i, 0]:.5f}   {Z[i, 1]:.5f}   {Zr[i, 1]:.5f}")
np.savez("../../numerical_results/chapter04/lotka_volterra_data.npz",
         t=tr[::10], Z=Z[::10], Zp=results["plain"][::10], Zr=Zr[::10])
