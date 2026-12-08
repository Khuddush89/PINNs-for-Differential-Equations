# Program 7.13: a learned correction of a coarse time stepper.  Pendulum
# theta'' = -sin(theta), state y = (theta, omega).  Coarse step: explicit Euler
# with h = 0.2.  Corrected step: y + h F(y) + h^2 N(y), where the network N
# (2 -> 20 -> 20 -> 2, tanh) is trained on one-step pairs from 20 accurate
# trajectories (theta0 in [-2, 2], omega0 in [-1, 1], 50 steps each).  Test: 10 new
# initial values, rolled out for 50 steps (t = 10); compared with Euler, Heun
# (second order) and classical RK4 on the same step.
import numpy as np, torch
from scipy.integrate import solve_ivp
from pinn_lib import mlp, train, Timer

h, n = 0.2, 50
F = lambda y: np.stack([y[..., 1], -np.sin(y[..., 0])], -1)
def exact(y0):
    s = solve_ivp(lambda t, y: [y[1], -np.sin(y[0])], (0, h*n), y0, t_eval=h*np.arange(n + 1), rtol=1e-11, atol=1e-12)
    return s.y.T
rng = np.random.default_rng(0)
def starts(m): return np.stack([rng.uniform(-2, 2, m), rng.uniform(-1, 1, m)], 1)
train_traj = [exact(y0) for y0 in starts(20)]; test_y0 = starts(10); test_traj = [exact(y0) for y0 in test_y0]
Y0 = torch.tensor(np.concatenate([t[:-1] for t in train_traj])); Y1 = torch.tensor(np.concatenate([t[1:] for t in train_traj]))
net = mlp(n_in=2, n_out=2, width=20, depth=2, seed=0)
Ft = lambda y: torch.stack([y[:, 1], -torch.sin(y[:, 0])], 1)
loss = lambda: torch.mean((Y0 + h*Ft(Y0) + h*h*net(Y0) - Y1)**2)/h**4
with Timer() as tm: train(net.parameters(), loss, adam=2000, lr=1e-2, lbfgs=500)
def roll(step):
    y = test_y0.copy(); out = [y]
    for _ in range(n): y = step(y); out.append(y)
    return np.stack(out, 1)
euler = lambda y: y + h*F(y)
heun = lambda y: y + h/2*(F(y) + F(y + h*F(y)))
def rk4(y):
    k1 = F(y); k2 = F(y + h/2*k1); k3 = F(y + h/2*k2); k4 = F(y + h*k3); return y + h/6*(k1 + 2*k2 + 2*k3 + k4)
def corrected(y):
    with torch.no_grad(): return y + h*F(y) + h*h*net(torch.tensor(y)).numpy()
ref = np.stack(test_traj, 0)
print(f"{len(Y0)} training pairs, training {tm.s:.1f} s, final one-step loss {loss().item():.3e}")
print("method             max |theta error| at t = 10   F evaluations per step")
for name, step, nf in (("explicit Euler", euler, 1), ("Euler + network", corrected, 1), ("Heun", heun, 2), ("RK4", rk4, 4)):
    E = np.abs(roll(step)[..., 0] - ref[..., 0])
    print(f"{name:16s}   {E[:, -1].max():.3e}                    {nf}")
