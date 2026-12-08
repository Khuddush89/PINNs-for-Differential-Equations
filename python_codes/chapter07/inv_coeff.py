# Program 7.4: recovering a coefficient field.  -(k(x) u')' = f on (0, 1),
# u(0) = u(1) = 0, with k(x) = 1 + 0.5 sin(2 pi x) and u = sin(pi x); u is
# measured at 25 points with noise 0, 0.1 % and 1 %.  PINN: two networks,
# u = x(1 - x) N1(x) and k = softplus(N2(x)).  Classical: output least squares
# with k piecewise linear on 21 nodes, a finite-difference forward solver and
# a smoothness (Tikhonov) penalty alpha |D2 k|^2, alpha chosen by the
# discrepancy principle (largest alpha with rms misfit <= 1.1 x noise level).  k is determined only where u' != 0;
# here u'(1/2) = 0.
import numpy as np, torch
from scipy.optimize import least_squares
from pinn_lib import mlp, train, d, Timer

pi = np.pi; ke = lambda x: 1 + 0.5*np.sin(2*pi*x)
f = lambda x: -(pi*np.cos(2*pi*x)*pi*np.cos(pi*x) - ke(x)*pi**2*np.sin(pi*x))
xd = np.linspace(0, 1, 27)[1:-1]; xt = np.linspace(0, 1, 201)
mid, out = np.abs(xt - 0.5) <= 0.05, (xt >= 0.1) & (xt <= 0.9) & (np.abs(xt - 0.5) > 0.05)
Xc = torch.linspace(0, 1, 101).reshape(-1, 1); Fc = torch.tensor(f(Xc.numpy()))
def fd_solve(knodes, n=200):                                   # -(k u')' = f, k linear between 21 nodes
    x = np.linspace(0, 1, n + 1); h = 1/n; xm = (x[:-1] + x[1:])/2
    km = np.interp(xm, np.linspace(0, 1, 21), knodes)
    A = (np.diag(km[:-1] + km[1:]) - np.diag(km[1:-1], 1) - np.diag(km[1:-1], -1))/h**2
    u = np.zeros(n + 1); u[1:-1] = np.linalg.solve(A, f(x[1:-1])); return x, u
print("noise    method   max|k err| on [0.1,0.9] \\ mid   max|k err| near 1/2   max|u err|   time (s)")
out_npz = {}
for lev in (0.0, 0.001, 0.01):
    ud = np.sin(pi*xd) + lev*np.random.default_rng(1).standard_normal(xd.size)
    Xd, Ud = torch.tensor(xd).reshape(-1, 1), torch.tensor(ud).reshape(-1, 1)
    n1, n2 = mlp(seed=0), mlp(seed=1)
    u = lambda x: x*(1 - x)*n1(x); k = lambda x: torch.nn.functional.softplus(n2(x)) + 0.05
    def loss():
        x = Xc.clone().requires_grad_(True); flux = k(x)*d(u(x), x)
        return torch.mean((u(Xd) - Ud)**2) + 1e-3*torch.mean((d(flux, x) + Fc)**2)
    with Timer() as tm: train(list(n1.parameters()) + list(n2.parameters()), loss, adam=3000, lbfgs=1500)
    with torch.no_grad():
        X = torch.tensor(xt).reshape(-1, 1); kp = k(X).numpy().ravel(); up = u(X).numpy().ravel()
    ek = np.abs(kp - ke(xt))
    print(f"{lev:5.3f}    PINN     {ek[out].max():.3e}                    {ek[mid].max():.3e}"
          f"           {np.abs(up - np.sin(pi*xt)).max():.2e}     {tm.s:5.1f}")
    D2 = np.diff(np.eye(21), 2, axis=0)
    with Timer() as tl:
        for al in (1e-1, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6):
            def resid(kn):
                x, uu = fd_solve(kn); return np.concatenate([np.interp(xd, x, uu) - ud, np.sqrt(al)*(D2 @ kn)])
            g = least_squares(resid, np.ones(21), bounds=(0.05, 10))
            if np.sqrt(np.mean(g.fun[:xd.size]**2)) <= 1.1*lev: break
    kl = np.interp(xt, np.linspace(0, 1, 21), g.x); el = np.abs(kl - ke(xt)); x, ul = fd_solve(g.x)
    print(f"         OLS-FD   {el[out].max():.3e}                    {el[mid].max():.3e}"
          f"           {np.abs(np.interp(xt, x, ul) - np.sin(pi*xt)).max():.2e}     {tl.s:5.1f}   (alpha = {al:.0e})")
    out_npz[f"kp{lev}"] = kp; out_npz[f"kl{lev}"] = kl
np.savez("../../numerical_results/chapter07/inv_coeff.npz", xt=xt, ke=ke(xt),
         **{k.replace(".", "_"): v for k, v in out_npz.items()})
