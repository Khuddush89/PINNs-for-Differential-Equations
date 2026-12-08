# Program 5.x: time marching for the wave equation of Program 5.7 on [0, 4]:
# four windows of length L = 1.  In window j the trial function is
#   u = U_s(x) + L tau V_s(x) + tau^2 x(1-x) N_j(x, tau),  t = t_s + L tau,
# where U_s = u(., t_s) and V_s = u_t(., t_s) come from the previous window
# (exact data in the first).  U_s, V_s and their second x-derivatives are
# tabulated at the collocation and test abscissae, so that the residual
# u_tt - u_xx needs only the current network.
import math, numpy as np, torch
from pde_pinn import mlp, sobol, D, train

pi, L, W = math.pi, 1.0, 4
ue = lambda x, t: np.cos(pi*t)*np.sin(pi*x) + 0.5*np.cos(3*pi*t)*np.sin(3*pi*x)
P = sobol(2048, [0, 0], [1, 1]).detach()
xs = torch.cat([P[:, 0], torch.linspace(0, 1, 101, dtype=torch.float64)])   # collocation + test x
nc = P.shape[0]; taus = torch.linspace(0, 1, 26, dtype=torch.float64)
Us = torch.sin(pi*xs) + 0.5*torch.sin(3*pi*xs); Vs = 0*xs
Usxx = -pi**2*torch.sin(pi*xs) - 4.5*pi**2*torch.sin(3*pi*xs); Vsxx = 0*xs
print(" window   final loss   max error in window   error at window end")
for j in range(W):
    net = mlp(width=40, depth=3, seed=0)
    def parts(x, tau):
        X = torch.stack([x, tau], 1).requires_grad_(True)
        B = X[:, 1:]**2*X[:, :1]*(1 - X[:, :1])*net(X); return X, B
    Xc, _ = parts(P[:, 0], P[:, 1])
    def loss():
        X, B = parts(P[:, 0], P[:, 1])
        Btt = D(D(B, X, 1), X, 1); Bxx = D(D(B, X, 0), X, 0)
        r = Btt/L**2 - (Usxx[:nc, None] + L*X[:, 1:]*Vsxx[:nc, None] + Bxx)
        return torch.mean(r**2)
    h = train(net.parameters(), loss, adam=3000, lbfgs=1500)
    err = 0.0
    for tau in taus:                                     # test grid: last 101 abscissae
        X, B = parts(xs[nc:], tau + 0*xs[nc:])
        U = Us[nc:] + L*tau*Vs[nc:] + B.detach().ravel()
        e = np.abs(U.numpy() - ue(xs[nc:].numpy(), j*L + L*tau.item())).max(); err = max(err, e)
    X, B = parts(xs, 1 + 0*xs)                           # values at the window end
    Bt = D(B, X, 1); Bxx = D(D(B, X, 0), X, 0); Btxx = D(D(Bt, X, 0), X, 0)
    Us, Vs, Usxx, Vsxx = ((Us + L*Vs + B.ravel()).detach(), (Vs + Bt.ravel()/L).detach(),
                          (Usxx + L*Vsxx + Bxx.ravel()).detach(), (Vsxx + Btxx.ravel()/L).detach())
    print(f"   {j + 1}      {h[-1]:.3e}      {err:.3e}             {e:.3e}")
