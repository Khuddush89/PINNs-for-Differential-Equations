# Program 4.6: u'' + (2 pi)^2 u = 0, u(0) = 1, u'(0) = 0 (exact cos 2 pi t)
# on [0, T] for T = 1, 2, 4, 8 periods with the same network and the same
# training budget; 50 collocation points per period.
import math, numpy as np, torch
from ode_pinn import mlp, points, d, train, max_error

w = 2*math.pi
exact = lambda s: torch.cos(w*s)
print("   T   points   final loss    max error")
curves = {}
for T in (1, 2, 4, 8):
    net = mlp(width=32, depth=3, seed=0)
    u = lambda s: 1 + s**2*net(s/T)              # hard initial conditions
    t = points(0, T, 50*T + 1)
    def loss():
        U = u(t); return torch.mean(((d(d(U, t), t) + w**2*U)/w**2)**2)
    hist = train(net.parameters(), loss, adam=5000, lbfgs=1000)
    print(f"  {T:2d}    {50*T + 1:4d}    {hist[-1]:.3e}     {max_error(u, exact, 0, T):.3e}")
    tt = torch.linspace(0, T, 100*T + 1).reshape(-1, 1)
    with torch.no_grad():
        curves[f"u{T}"] = u(tt).numpy().ravel()
np.savez("../../numerical_results/chapter04/oscillator_periods_data.npz", **curves)
