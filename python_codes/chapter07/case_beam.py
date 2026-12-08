# Program 7.17: case study, bending stiffness of a beam.  Simply supported
# Euler-Bernoulli beam EI w'''' = q on (0, 1) with uniform load q = 1 and true
# EI = 2, so w = x(1 - 2x^2 + x^3)/(24 EI).  Six deflection readings at
# x = 1/7, ..., 6/7 with noise 2 % of the maximum deflection.  (a) closed form:
# w is proportional to 1/EI, a one-parameter linear least-squares problem;
# (b) PINN with w = x(1 - x) N(x) (deflections scaled by 100), the moment
# conditions w''(0) = w''(1) = 0 as penalties and trainable log EI.
import numpy as np, torch
from pinn_lib import mlp, train, d, Timer

EI0 = 2.0; phi = lambda x: x*(1 - 2*x**2 + x**3)/24
xd = np.arange(1, 7)/7; wmax = phi(0.5)/EI0
wd = phi(xd)/EI0 + 0.02*wmax*np.random.default_rng(0).standard_normal(6)
inv = np.dot(phi(xd), wd)/np.dot(phi(xd), phi(xd))
r = wd - phi(xd)*inv; se_inv = np.sqrt(np.sum(r**2)/5/np.dot(phi(xd), phi(xd)))
print(f"maximum deflection 5/(384 EI) = {wmax:.6f}")
print(f"(a) closed-form least squares: EI = {1/inv:.4f}, rel. error {abs(1/inv - EI0)/EI0:.2e},"
      f" approx. s.e. {se_inv/inv**2:.4f}")
net = mlp(seed=0); lE = torch.zeros(1, requires_grad=True)
w = lambda x: x*(1 - x)*net(x)                       # 100 x deflection
Xd, Wd = torch.tensor(xd).reshape(-1, 1), torch.tensor(100*wd).reshape(-1, 1)
X = torch.linspace(0, 1, 101).reshape(-1, 1); E = torch.tensor([[0.0], [1.0]])
def loss():
    x = X.clone().requires_grad_(True); W2 = d(d(w(x), x), x); W4 = d(d(W2, x), x)
    e = E.clone().requires_grad_(True); M = d(d(w(e), e), e)
    return torch.mean((w(Xd) - Wd)**2) + 1e-4*torch.mean((torch.exp(lE)*W4 - 100)**2) + torch.sum(M**2)
with Timer() as tm: train(list(net.parameters()) + [lE], loss, adam=3000, lbfgs=1500)
EIp = np.exp(lE.item())
print(f"(b) PINN: EI = {EIp:.4f}, rel. error {abs(EIp - EI0)/EI0:.2e}, {tm.s:.1f} s")
