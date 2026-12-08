# Program 6.14: kernel compression.  y'(t) = -y(t) + 2 int_0^t e^{-(t-s)} y(s) ds,
# y(0) = 1, on [0, 5], exact y = e^{-t} cosh(sqrt(2) t).  The exponential kernel
# gives z = int_0^t e^{-(t-s)} y ds the local equation z' = y - z, z(0) = 0.
#  PINN (a): one output, the integral by 30-point Gauss-Legendre quadrature;
#  PINN (b): two outputs (y, z) and the local system y' = -y + 2z, z' = y - z.
import math, time, numpy as np, torch
from frac_lib import mlp, train, d

T = 5.0; ex = lambda t: np.exp(-t)*np.cosh(math.sqrt(2)*t)
tc = torch.linspace(0, T, 201)[1:].reshape(-1, 1); tt = np.linspace(0, T, 501)
xq, wq = np.polynomial.legendre.leggauss(30); xq, wq = torch.tensor(xq), torch.tensor(wq)
net = mlp(seed=0); u = lambda t: 1 + t*net(t/T)
def loss_a():
    x = tc.clone().requires_grad_(True); S = x*(xq + 1)/2
    I = x/2*((torch.exp(-(x - S))*u(S.reshape(-1, 1)).reshape(S.shape)) @ wq).reshape(-1, 1)
    return torch.mean((d(u(x), x) + u(x) - 2*I)**2)
t0 = time.time(); h = train(net.parameters(), loss_a)
with torch.no_grad(): E = np.abs(u(torch.tensor(tt).reshape(-1, 1)).numpy().ravel() - ex(tt)).max()
print(f"(a) quadrature PINN:   final loss {h[-1]:.3e}, max error {E:.3e}, {time.time() - t0:5.1f} s")
net = mlp(n_out=2, seed=0)
def yz(t):
    N = net(t/T); return 1 + t*N[:, :1], t*N[:, 1:]
def loss_b():
    x = tc.clone().requires_grad_(True); y, z = yz(x)
    return torch.mean((d(y, x) + y - 2*z)**2 + (d(z, x) - y + z)**2)
t0 = time.time(); h = train(net.parameters(), loss_b)
with torch.no_grad(): E = np.abs(yz(torch.tensor(tt).reshape(-1, 1))[0].numpy().ravel() - ex(tt)).max()
print(f"(b) local-system PINN: final loss {h[-1]:.3e}, max error {E:.3e}, {time.time() - t0:5.1f} s")
