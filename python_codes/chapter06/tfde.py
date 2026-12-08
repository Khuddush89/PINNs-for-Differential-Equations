# Program 6.6: the time-fractional diffusion equation D_t^a u = u_xx on
# (0, 1) x (0, 1], u(x, 0) = sin(pi x), u(0, t) = u(1, t) = 0, a = 0.5, with
# exact solution u = E_a(-pi^2 t^a) sin(pi x).
#  FD: L1 in time (uniform or graded) + central differences in space, M = 128;
#  PINN: Gauss-Jacobi in s = t^a, u = sin(pi x) + s x (1 - x) N(x, s).
import math, time, numpy as np, torch
import scipy.sparse as sp, scipy.sparse.linalg as spla
from frac_lib import ml, l1_matrix, jacobi01, mlp, train, d

a, pi = 0.5, math.pi
def fd(tg, M=128):
    h = 1/M; x = np.linspace(0, 1, M + 1)[1:-1]; A = l1_matrix(a, tg); N = len(tg) - 1
    L = sp.diags([1.0, -2.0, 1.0], [-1, 0, 1], (M - 1, M - 1))/h**2
    U = np.zeros((N + 1, M - 1)); U[0] = np.sin(pi*x)
    for n in range(1, N + 1):
        rhs = -(A[n, :n] @ U[:n])                    # sum_{j<n} A[n,j] u_j
        U[n] = spla.spsolve((A[n, n]*sp.eye(M - 1) - L).tocsc(), rhs)
    E = np.abs(U - np.outer(ml(a, -pi**2*tg**a), np.sin(pi*x))).max()
    return E
print("FD (L1 + central, h = 1/128): maximum error over the grid")
print("    N   uniform     graded (r = 3)   time (graded, s)")
for N in (16, 32, 64, 128):
    t0 = time.time(); eg = fd((np.arange(N + 1)/N)**3); tg = time.time() - t0
    print(f"  {N:3d}   {fd(np.linspace(0, 1, N + 1)):.3e}   {eg:.3e}        {tg:.2f}")
Q = 16; sq, wq = jacobi01(Q, -a, a - 1); sq, wq = torch.tensor(sq), torch.tensor(wq); c = a/math.gamma(1 - a)
eng = torch.quasirandom.SobolEngine(2, scramble=True, seed=0); P = eng.draw(1000).double()
xc, tc = P[:, :1], P[:, 1:]
net = mlp(n_in=2, width=30, seed=0)
u = lambda x, s: torch.sin(pi*x) + s*x*(1 - x)*net(torch.cat([x, s], 1))
def loss():
    X = xc.repeat_interleave(Q, 0); S = (tc**a*sq**a).reshape(-1, 1).requires_grad_(True)
    g = d(u(X, S), S).reshape(-1, Q)
    x = xc.clone().requires_grad_(True); U = u(x, tc**a); uxx = d(d(U, x), x)
    return torch.mean((c*(g @ wq).reshape(-1, 1) - uxx)**2)
t0 = time.time(); hist = train(net.parameters(), loss)
xs, ts = np.meshgrid(np.linspace(0, 1, 51), np.linspace(0, 1, 51), indexing="ij")
with torch.no_grad():
    Up = u(torch.tensor(xs.reshape(-1, 1)), torch.tensor(ts.reshape(-1, 1))**a).numpy().reshape(51, 51)
Ue = np.sin(pi*xs)*ml(a, -pi**2*ts[0]**a)[None, :]
print(f"Gauss-Jacobi PINN: final loss {hist[-1]:.3e}, {len(hist)} evaluations, "
      f"max error {np.abs(Up - Ue).max():.3e}, {time.time() - t0:.0f} s")
np.savez("../../numerical_results/chapter06/tfde.npz", xs=xs, ts=ts, Up=Up, Ue=Ue)
