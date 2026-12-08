# Program 6.3: PINNs for the fractional relaxation equation D^a u = -u,
# u(0) = 1, on [0, 1], exact solution u = E_a(-t^a).
#  (a) L1-fPINN: network values on a uniform grid, Caputo derivative by L1;
#  (b) the same on a graded grid t_j = (j/N)^r, r = (2 - a)/a;
#  (c) Gauss-Jacobi PINN in the variable s = t^a: u = 1 + s N(s) and
#      D^a u(t) = a/Gamma(1-a) sum_q w_q g(t^a s_q^a), g = du/ds,
#      with the Jacobi weight (1 - s)^(-a) s^(a-1).
# The L1 finite-difference solutions on the same grids are given for comparison.
import math, time, numpy as np, torch
from frac_lib import ml, l1_matrix, jacobi01, mlp, train, d

N, Q = 100, 20
res = {}
for a in (0.5, 0.8):
    r = (2 - a)/a; tt = np.linspace(0, 1, 201); ue = ml(a, -tt**a)
    print(f"alpha = {a}:  variant                 final loss   evals   max error   time (s)")
    for name, tg in (("L1-fPINN, uniform", np.linspace(0, 1, N + 1)),
                     ("L1-fPINN, graded ", (np.arange(N + 1)/N)**r)):
        A = torch.tensor(l1_matrix(a, tg))[1:]; T = torch.tensor(tg).reshape(-1, 1)
        net = mlp(seed=0); u = lambda t: 1 + t*net(t)
        t0 = time.time()
        h = train(net.parameters(), lambda: torch.mean((A @ u(T) + u(T)[1:])**2))
        with torch.no_grad(): E = np.abs(u(torch.tensor(tt).reshape(-1, 1)).numpy().ravel() - ue).max()
        print(f"     {name}             {h[-1]:.3e}   {len(h):5d}   {E:.3e}   {time.time() - t0:6.1f}")
        Af = l1_matrix(a, tg); U = np.concatenate([[1.0], np.linalg.solve(Af[1:, 1:] + np.eye(N), -Af[1:, 0])])
        print(f"     L1 scheme on the same grid                    max error   {np.abs(U - ml(a, -tg**a)).max():.3e}")
    sq, wq = jacobi01(Q, -a, a - 1); sq, wq = torch.tensor(sq), torch.tensor(wq)
    tc = torch.linspace(0, 1, N + 1)[1:].reshape(-1, 1); c = a/math.gamma(1 - a)
    net = mlp(seed=0); u = lambda s: 1 + s*net(s)
    def loss():
        S = (tc**a*sq**a).reshape(-1, 1).requires_grad_(True)
        g = d(u(S), S).reshape(len(tc), Q)
        return torch.mean((c*(g @ wq).reshape(-1, 1) + u(tc**a))**2)
    t0 = time.time(); h = train(net.parameters(), loss)
    with torch.no_grad(): ug = u(torch.tensor(tt**a).reshape(-1, 1)).numpy().ravel()
    print(f"     Gauss-Jacobi PINN in s = t^a  {h[-1]:.3e}   {len(h):5d}   {np.abs(ug - ue).max():.3e}   {time.time() - t0:6.1f}")
    res[f"gj{int(10*a)}"] = ug - ue
    tu = np.linspace(0, 1, N + 1); Af = l1_matrix(a, tu)
    U = np.concatenate([[1.0], np.linalg.solve(Af[1:, 1:] + np.eye(N), -Af[1:, 0])])
    res[f"l1u{int(10*a)}"] = U - ml(a, -tu**a)
np.savez("../../numerical_results/chapter06/fode_pinn.npz", tt=tt, tu=np.linspace(0, 1, N + 1), **res)
