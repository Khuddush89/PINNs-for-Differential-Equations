# Program 7.10: gradient-enhanced PINNs.  -u'' = f on (0, 1), u(0) = u(1) = 0
# (built in by u = sin(pi x) N(x); Program 7.6 shows why not x(1 - x) N(x)),
# u = sin(2 pi x) + 0.2 sin(6 pi x), with M uniform collocation points.
# PINN loss mean r^2; gPINN loss mean r^2 + w mean (r')^2, r' by automatic
# differentiation.  Adam 3000 + L-BFGS 1000, seeds 0, 1, 2 (some seeds
# stall in a poor local minimum, so medians are reported as well).
import numpy as np, torch
from pinn_lib import mlp, train, d, Timer

pi = np.pi
ue = lambda x: np.sin(2*pi*x) + 0.2*np.sin(6*pi*x)
due = lambda x: 2*pi*np.cos(2*pi*x) + 1.2*pi*np.cos(6*pi*x)
f = lambda x: (2*pi)**2*torch.sin(2*pi*x) + 0.2*(6*pi)**2*torch.sin(6*pi*x)
xt = torch.linspace(0, 1, 1001).reshape(-1, 1)
def run(M, w, seed=0):
    net = mlp(seed=seed); u = lambda x: torch.sin(pi*x)*net(x)
    X = torch.linspace(0, 1, M + 2)[1:-1].reshape(-1, 1)
    def loss():
        x = X.clone().requires_grad_(True); r = d(d(u(x), x), x) + f(x)
        return torch.mean(r**2) + (w*torch.mean(d(r, x)**2) if w else 0)
    with Timer() as tm: train(net.parameters(), loss, adam=3000, lbfgs=1000)
    x = xt.clone().requires_grad_(True); U = u(x); dU = d(U, x)
    return (np.abs(U.detach().numpy().ravel() - ue(xt.numpy().ravel())).max(),
            np.abs(dU.detach().numpy().ravel() - due(xt.numpy().ravel())).max(), tm.s)
print("  M   method         max |u error|, seeds 0, 1, 2    median      median max |u' error|")
for M in (16, 32, 64):
    for name, w in (("PINN", 0), ("gPINN w=0.01", 0.01), ("gPINN w=0.1", 0.1)):
        R = [run(M, w, s) for s in (0, 1, 2)]; e0 = [r[0] for r in R]; e1 = [r[1] for r in R]
        print(f"{M:4d}   {name:13s}  {e0[0]:.2e} {e0[1]:.2e} {e0[2]:.2e}    {np.median(e0):.2e}    {np.median(e1):.2e}")
