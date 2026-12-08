# Program 6.13: the Volterra integro-differential equation
#   y'(t) = -int_0^t cos(t - s) y(s) ds,  y(0) = 1,  on [0, 10],
# with exact solution y = 1/2 + cos(sqrt(2) t)/2.
#  (a) trapezoidal scheme (trapezoidal rule for the ODE and the integral);
#  (b) RK4 for the equivalent ODE system with z1 = int cos(t-s) y ds,
#      z2 = int sin(t-s) y ds  (z1' = y - z2, z2' = z1);
#  (c) PINN with the integral evaluated by Gauss-Legendre quadrature on [0, t].
import math, time, numpy as np, torch
from frac_lib import mlp, train, d

T = 10.0; ex = lambda t: 0.5 + 0.5*np.cos(math.sqrt(2)*t)
print("trapezoidal scheme:   h      max error      RK4 on the ODE system: max error")
for h in (0.1, 0.05, 0.025):
    N = int(round(T/h)); t = h*np.arange(N + 1); y = np.empty(N + 1); y[0] = 1.0
    Fp = 0.0
    for n in range(N):
        w = np.full(n + 2, h); w[0] = w[-1] = h/2               # trapezoid on [0, t_{n+1}]
        K = np.cos(t[n+1] - t[:n+2])
        known = np.dot(w[:-1]*K[:-1], y[:n+1])                 # all terms except j = n+1
        # y_{n+1} = y_n + h/2 (F_n + F_{n+1}),  F_{n+1} = -(known + h/2 y_{n+1})
        y[n+1] = (y[n] + h/2*(Fp - known))/(1 + h*h/4)
        Fp = -(known + h/2*y[n+1])
    e1 = np.abs(y - ex(t)).max()
    Y = np.array([1.0, 0.0, 0.0]); f = lambda Y: np.array([-Y[1], Y[0] - Y[2], Y[1]]); E = 0
    for n in range(N):
        k1 = f(Y); k2 = f(Y + h/2*k1); k3 = f(Y + h/2*k2); k4 = f(Y + h*k3)
        Y = Y + h/6*(k1 + 2*k2 + 2*k3 + k4); E = max(E, abs(Y[0] - ex((n + 1)*h)))
    print(f"                    {h:.3f}    {e1:.3e}                          {E:.3e}")
xq, wq = np.polynomial.legendre.leggauss(30); xq, wq = torch.tensor(xq), torch.tensor(wq)
tc = torch.linspace(0, T, 201)[1:].reshape(-1, 1)
net = mlp(width=30, seed=0); u = lambda t: 1 + t*net(t/T)
def loss():
    x = tc.clone().requires_grad_(True); S = x*(xq + 1)/2          # nodes on [0, t]
    I = x/2*((torch.cos(x - S)*u(S.reshape(-1, 1)).reshape(S.shape)) @ wq).reshape(-1, 1)
    return torch.mean((d(u(x), x) + I)**2)
t0 = time.time(); hist = train(net.parameters(), loss, adam=3000, lbfgs=1500)
tt = np.linspace(0, T, 1001)
with torch.no_grad(): E = np.abs(u(torch.tensor(tt).reshape(-1, 1)).numpy().ravel() - ex(tt))
print(f"PINN (30-point Gauss-Legendre): final loss {hist[-1]:.3e}, max error {E.max():.3e}, {time.time() - t0:.0f} s")
np.savez("../../numerical_results/chapter06/ide_volterra.npz", tt=tt, E=E, ye=ex(tt))
