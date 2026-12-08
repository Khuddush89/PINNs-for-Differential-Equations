# Program 4.11: the convection-diffusion BVP -eps u'' + u' = 0, u(0) = 0,
# u(1) = 1, whose solution has a boundary layer of width O(eps) at x = 1.
# PINN (101 uniform points, hard conditions) against central and upwind
# finite differences on the same 100 subintervals.
import numpy as np, torch
from ode_pinn import mlp, points, d, train, max_error
from classical import fd_bvp

x = points(0, 1, 101)
xx = torch.linspace(0, 1, 2001).reshape(-1, 1)
out = {"x": xx.numpy().ravel()}
print("   eps    PINN loss    PINN error   central FD   upwind FD")
for eps in (0.1, 0.02, 0.005):
    exact = lambda s: torch.expm1(s/eps)/np.expm1(1/eps)
    net = mlp(width=32, depth=3, seed=0)
    u = lambda s: s + s*(1 - s)*net(s)
    loss = lambda: torch.mean((-eps*d(d(u(x), x), x) + d(u(x), x))**2)
    hist = train(net.parameters(), loss, adam=5000, lbfgs=2000)
    e_pinn = max_error(u, exact, 0, 1)
    # central differences for -u'' + (1/eps) u' = 0
    xs, Uc = fd_bvp(lambda s: 0*s + 1/eps, lambda s: 0*s, lambda s: 0*s, 0, 1, 0, 1, 100)
    ue = np.expm1(xs/eps)/np.expm1(1/eps)
    # first-order upwind: -eps(U_{i+1} - 2U_i + U_{i-1})/h^2 + (U_i - U_{i-1})/h = 0
    n, h = 100, 0.01
    A = np.zeros((n - 1, n - 1)); rhs = np.zeros(n - 1)
    for i in range(n - 1):
        A[i, i] = 2*eps/h**2 + 1/h
        if i > 0: A[i, i - 1] = -eps/h**2 - 1/h
        if i < n - 2: A[i, i + 1] = -eps/h**2
    rhs[-1] = eps/h**2
    Uu = np.concatenate([[0], np.linalg.solve(A, rhs), [1]])
    print(f"  {eps:5.3f}   {hist[-1]:.3e}    {e_pinn:.3e}    {np.abs(Uc - ue).max():.3e}    "
          f"{np.abs(Uu - ue).max():.3e}")
    with torch.no_grad(): out[f"u{int(1000*eps)}"] = u(xx).numpy().ravel()
np.savez("../../numerical_results/chapter04/convection_diffusion_data.npz", **out)
