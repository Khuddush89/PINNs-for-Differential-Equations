# Program 7.2: identifying the damping c and stiffness k of y'' + c y' + k y = 0,
# y(0) = 1, y'(0) = 0 (true c = 0.4, k = 4) from 40 samples on [0, 6] with
# Gaussian noise of 0, 1 and 5 % of max|y|: a PINN with trainable c, k
# against nonlinear least squares on the exact solution formula.
import numpy as np, torch
from scipy.optimize import least_squares
from pinn_lib import mlp, train, d, Timer

c0, k0, T = 0.4, 4.0, 6.0
def y_exact(t, c, k):
    w = np.sqrt(k - c**2/4); return np.exp(-c*t/2)*(np.cos(w*t) + c/(2*w)*np.sin(w*t))
td = np.linspace(0, T, 40); tc = torch.linspace(0, T, 200).reshape(-1, 1)
print("noise   method   c         k        rel. err c  rel. err k  time (s)")
res = {}
for lev in (0.0, 0.01, 0.05):
    yd = y_exact(td, c0, k0) + lev*np.random.default_rng(0).standard_normal(td.size)
    Td, Yd = torch.tensor(td).reshape(-1, 1), torch.tensor(yd).reshape(-1, 1)
    net = mlp(seed=0); lc = torch.zeros(1, requires_grad=True); lk = torch.zeros(1, requires_grad=True)
    u = lambda t: net(t/T)                   # c = e^lc, k = e^lk keep both positive
    def loss():
        t = tc.clone().requires_grad_(True); U = u(t); Ut = d(U, t)
        r = d(Ut, t) + torch.exp(lc)*Ut + torch.exp(lk)*U
        return torch.mean((u(Td) - Yd)**2) + torch.mean(r**2)/100
    with Timer() as tm: train(list(net.parameters()) + [lc, lk], loss, adam=3000, lbfgs=1500)
    cp, kp = np.exp(lc.item()), np.exp(lk.item())
    with Timer() as tl:
        f = least_squares(lambda p: y_exact(td, *p) - yd, [1.0, 1.0], bounds=([0, 0.1], [5, 20]))
    J = f.jac; s2 = np.sum(f.fun**2)/(td.size - 2); se = np.sqrt(np.diag(s2*np.linalg.inv(J.T @ J)))
    for name, (cc, kk), tt in (("PINN", (cp, kp), tm.s), ("LS", f.x, tl.s)):
        print(f"{lev:4.2f}    {name:5s}  {cc:.6f}  {kk:.6f}  {abs(cc - c0)/c0:.2e}    {abs(kk - k0)/k0:.2e}    {tt:6.2f}")
    print(f"        LS standard errors: c {se[0]:.1e}, k {se[1]:.1e}")
    res[f"yd{int(lev*100)}"] = yd
    with torch.no_grad(): res[f"up{int(lev*100)}"] = u(torch.linspace(0, T, 301).reshape(-1, 1)).numpy().ravel()
np.savez("../../numerical_results/chapter07/inv_ode.npz", td=td, tt=np.linspace(0, T, 301),
         ye=y_exact(np.linspace(0, T, 301), c0, k0), **res)
