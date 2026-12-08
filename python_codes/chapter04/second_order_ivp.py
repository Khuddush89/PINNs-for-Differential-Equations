# Program 4.5: the damped oscillator u'' + 0.4 u' + 4 u = 0, u(0) = 1,
# u'(0) = 0 on [0, 5], solved (a) as one second-order equation and (b) as
# a first-order system x' = v, v' = -4x - 0.4v, each with soft and with
# hard initial conditions.
import math, numpy as np, torch
from ode_pinn import mlp, points, d, train, max_error

wd = math.sqrt(3.96)
exact = lambda s: torch.exp(-0.2*s)*(torch.cos(wd*s) + 0.2/wd*torch.sin(wd*s))
T = 5.0
t = points(0, T, 101); t0 = torch.zeros(1, 1, requires_grad=True)
results, curves = [], {}

def run(name, n_out, make_u, loss_of):
    net = mlp(n_out=n_out, width=32, depth=3, seed=0)
    u = make_u(net)
    hist = train(net.parameters(), lambda: loss_of(u), adam=4000, lbfgs=1000)
    first = lambda s: u(s)[:, :1]
    results.append((name, hist[-1], max_error(first, exact, 0, T)))
    tt = torch.linspace(0, T, 501).reshape(-1, 1)
    with torch.no_grad():
        curves[name.split()[0] + "_" + name.split()[-1]] = (first(tt) - exact(tt)).numpy().ravel()

# (a) second-order residual u'' + 0.4u' + 4u
def res2(u, s):
    U = u(s); U1 = d(U, s); return d(U1, s) + 0.4*U1 + 4*U
run("second-order soft", 1, lambda net: (lambda s: net(s/T)),
    lambda u: torch.mean(res2(u, t)**2) + (u(t0) - 1).pow(2).sum()
              + d(u(t0), t0).pow(2).sum())
run("second-order hard", 1, lambda net: (lambda s: 1 + s**2*net(s/T)),
    lambda u: torch.mean(res2(u, t)**2))

# (b) first-order system; the network has two outputs (x, v)
def res_sys(u, s):
    Y = u(s); x, v = Y[:, :1], Y[:, 1:]
    return torch.cat([d(x, s) - v, d(v, s) + 4*x + 0.4*v], 1)
run("system soft", 2, lambda net: (lambda s: net(s/T)),
    lambda u: torch.mean(res_sys(u, t)**2)
              + ((u(t0) - torch.tensor([[1.0, 0.0]]))**2).sum())
run("system hard", 2,
    lambda net: (lambda s: torch.tensor([[1.0, 0.0]]) + s*net(s/T)),
    lambda u: torch.mean(res_sys(u, t)**2))

print("formulation          final loss    max error in u")
for name, L, e in results:
    print(f"{name:19s}  {L:.3e}     {e:.3e}")
np.savez("../../numerical_results/chapter04/second_order_data.npz",
         t=np.linspace(0, T, 501), **curves)
