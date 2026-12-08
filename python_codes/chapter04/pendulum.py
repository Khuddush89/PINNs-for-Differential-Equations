# Program 4.9: the nonlinear pendulum theta'' + sin(theta) = 0,
# theta(0) = 2.5, theta'(0) = 0 on [0, 10]: one PINN on the whole interval
# and time marching with five windows, against RK4 and an accurate
# reference; energy E = theta'^2/2 - cos(theta) is conserved.
import math, numpy as np, torch
from scipy.integrate import solve_ivp
from ode_pinn import mlp, points, d, train
from classical import rk4

th0, T = 2.5, 10.0
F = lambda s, y: np.array([y[1], -math.sin(y[0])])
ref = solve_ivp(F, (0, T), [th0, 0.0], method="DOP853", rtol=1e-13,
                atol=1e-13, dense_output=True)
E0 = -math.cos(th0)

def window(a, b, tk, L, n=51, adam=3000, lbfgs=1000):
    """PINN on [tk, tk + L] with theta(tk) = a, theta'(tk) = b imposed hard."""
    net = mlp(width=32, depth=3, seed=0)
    u = lambda s: a + b*(s - tk) + (s - tk)**2*net((s - tk)/L)
    t = points(tk, tk + L, n)
    def loss():
        U = u(t); return torch.mean((d(d(U, t), t) + torch.sin(U))**2)
    hist = train(net.parameters(), loss, adam=adam, lbfgs=lbfgs)
    return u, hist[-1]

def evaluate(pieces):
    ts, us, es = [], [], []
    for u, tk, L in pieces:
        s = torch.linspace(tk, tk + L, 201).reshape(-1, 1).requires_grad_(True)
        U = u(s); U1 = d(U, s)
        ts.append(s.detach().numpy().ravel()); us.append(U.detach().numpy().ravel())
        es.append(0.5*U1.detach().numpy().ravel()**2 - np.cos(us[-1]))
    t, U, E = map(np.concatenate, (ts, us, es))
    return t, U, np.abs(U - ref.sol(t)[0]).max(), np.abs(E - E0).max()

u, L = window(th0, 0.0, 0.0, T, n=201, adam=5000, lbfgs=2000)
t1, U1, e1, dE1 = evaluate([(u, 0.0, T)])
print(f"single PINN on [0,10]: loss {L:.3e}, max error {e1:.3e}, energy deviation {dE1:.3e}")
pieces, a, b = [], th0, 0.0
for k in range(5):
    u, L = window(a, b, 2.0*k, 2.0)
    pieces.append((u, 2.0*k, 2.0))
    te = torch.tensor([[2.0*k + 2.0]], requires_grad=True); ue = u(te)
    a, b = ue.item(), d(ue, te).item()
t2, U2, e2, dE2 = evaluate(pieces)
print(f"time marching, 5 windows: max error {e2:.3e}, energy deviation {dE2:.3e}")
for n in (100, 200, 400):
    tg, Y = rk4(F, 0, [th0, 0.0], T, n)
    Er = 0.5*Y[:, 1]**2 - np.cos(Y[:, 0])
    print(f"RK4, {n} steps: max error {np.abs(Y[:, 0] - ref.sol(tg)[0]).max():.3e}, "
          f"energy deviation {np.abs(Er - E0).max():.3e}")
lin = th0*np.cos(t1)
dev = np.abs(lin - ref.sol(t1)[0]).max()
print(f"small-angle solution 2.5 cos t differs from theta by up to {dev:.3f}")
np.savez("../../numerical_results/chapter04/pendulum_data.npz",
         t1=t1, u1=U1, t2=t2, u2=U2, ref=ref.sol(t1)[0], lin=lin)
