# Program 5.12: steady incompressible Navier-Stokes equations,
#   (u.grad)u + grad p = (1/Re) Laplace u,  div u = 0,
# for the Kovasznay flow (Re = 20) on [-0.5, 1] x [-0.5, 1.5], with exact
#   u = 1 - e^{lam x} cos 2 pi y,  v = lam/(2 pi) e^{lam x} sin 2 pi y,
#   p = (1 - e^{2 lam x})/2,  lam = Re/2 - sqrt(Re^2/4 + 4 pi^2).
# Two PINNs with soft Dirichlet data for (u, v): (a) primitive variables
# (u, v, p); (b) stream function psi with u = psi_y, v = -psi_x, so that
# div u = 0 holds exactly.  Pressure is compared up to a constant.
import math, numpy as np, torch
from pde_pinn import mlp, grid, sobol, D, lap, train

Re = 20.0; lam = Re/2 - math.sqrt(Re**2/4 + 4*math.pi**2); tp = 2*math.pi
lo, hi = (-0.5, -0.5), (1.0, 1.5)
def exact(X):
    x, y = X[:, :1], X[:, 1:]; e = torch.exp(lam*x)
    return 1 - e*torch.cos(tp*y), lam/tp*e*torch.sin(tp*y), 0.5*(1 - torch.exp(2*lam*x))
X = sobol(2048, list(lo), list(hi))
s = torch.linspace(0, 1, 81)[:-1].reshape(-1, 1)
Xb = torch.cat([torch.cat([lo[0] + 1.5*s, lo[1] + 0*s], 1), torch.cat([hi[0] + 0*s, lo[1] + 2*s], 1),
                torch.cat([hi[0] - 1.5*s, hi[1] + 0*s], 1), torch.cat([lo[0] + 0*s, hi[1] - 2*s], 1)])
ub, vb, _ = exact(Xb)
scale = lambda X: torch.cat([(X[:, :1] - 0.25)/0.75, (X[:, 1:] - 0.5)/1.0], 1)
Xt = grid(101, lo, hi, interior=False); ue, ve, pe = (q.detach() for q in exact(Xt))
print(f"lambda = {lam:.6f}")
print("formulation        final loss   max err u   max err v   max err p    max |div u|   evals")
for form in ("primitive", "stream"):
    net = mlp(n_out=3 if form == "primitive" else 2, width=40, depth=4, seed=0)
    def fields(X, net=net, form=form):
        N = net(scale(X))
        if form == "primitive": return N[:, :1], N[:, 1:2], N[:, 2:]
        psi = N[:, :1]; return D(psi, X, 1), -D(psi, X, 0), N[:, 1:]
    def loss():
        U, V, P = fields(X)
        r1 = U*D(U, X, 0) + V*D(U, X, 1) + D(P, X, 0) - lap(U, X)/Re
        r2 = U*D(V, X, 0) + V*D(V, X, 1) + D(P, X, 1) - lap(V, X)/Re
        r3 = D(U, X, 0) + D(V, X, 1)
        Ub, Vb, _ = fields(Xb.clone().requires_grad_(True))
        return torch.mean(r1**2 + r2**2 + r3**2) + torch.mean((Ub - ub)**2 + (Vb - vb)**2)
    h = train(net.parameters(), loss, adam=3000, lbfgs=1500)
    Xg = Xt.clone().requires_grad_(True); U, V, P = fields(Xg)
    div = (D(U, Xg, 0) + D(V, Xg, 1)).abs().max().item()
    U, V, P = U.detach(), V.detach(), P.detach(); P = P - (P - pe).mean()
    print(f"{form:16s}   {h[-1]:.3e}    {(U - ue).abs().max().item():.3e}   {(V - ve).abs().max().item():.3e}"
          f"   {(P - pe).abs().max().item():.3e}    {div:.3e}     {len(h)}")
    if form == "primitive":
        np.savez("../../numerical_results/chapter05/kovasznay_data.npz", U=U.numpy().reshape(101, 101),
                 V=V.numpy().reshape(101, 101), EU=(U - ue).numpy().reshape(101, 101))
