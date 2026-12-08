# Program 6.15: the Fredholm integro-differential equation
#   y'(x) = e^x - lam x + lam int_0^1 x s y(s) ds,  y(0) = 1,  on [0, 1].
# y = e^x is a solution for every lam; it is the only one unless lam = 8.
#  Trapezoidal scheme (grid values and c = int s y ds solved together) and a
#  PINN (20-point Gauss-Legendre for c), for lam = 1, 7.9 and 8.
import numpy as np, torch
from frac_lib import mlp, train, d

xq, wq = np.polynomial.legendre.leggauss(20); xg = torch.tensor((xq + 1)/2).reshape(-1, 1); wg = torch.tensor(wq/2)
xt = torch.linspace(0, 1, 201).reshape(-1, 1); xc = torch.linspace(0, 1, 101)[1:].reshape(-1, 1)
print("        trapezoid (N = 100)            |  PINN")
print("  lam   max error   cond. number       |  max error   c = int s u ds")
for lam in (1.0, 7.9, 8.0):
    N = 100; h = 1/N; x = np.linspace(0, 1, N + 1)
    A = np.zeros((N + 2, N + 2)); rhs = np.zeros(N + 2)            # unknowns y_0..y_N, c
    A[0, 0] = 1; rhs[0] = 1
    for n in range(N):                                            # y_{n+1} - y_n = h/2 (F_n + F_{n+1})
        A[n+1, n+1], A[n+1, n] = 1, -1; A[n+1, N+1] = -h/2*lam*(x[n] + x[n+1])
        rhs[n+1] = h/2*(np.exp(x[n]) + np.exp(x[n+1]) - lam*(x[n] + x[n+1]))
    w = np.full(N + 1, h); w[0] = w[-1] = h/2
    A[N+1, :N+1] = -w*x; A[N+1, N+1] = 1                           # c = sum w_j x_j y_j
    cond = np.linalg.cond(A)
    try:
        Y = np.linalg.solve(A, rhs); e1 = f"{np.abs(Y[:-1] - np.exp(x)).max():.3e}"
    except np.linalg.LinAlgError:
        e1 = "singular "
    net = mlp(seed=0); u = lambda s: 1 + s*net(s)
    def loss():
        X = xc.clone().requires_grad_(True); c = torch.sum(wg*(xg*u(xg)).ravel())
        return torch.mean((d(u(X), X) - torch.exp(X) + lam*X - lam*X*c)**2)
    train(net.parameters(), loss)
    with torch.no_grad():
        E = (u(xt) - torch.exp(xt)).abs().max().item(); c = torch.sum(wg*(xg*u(xg)).ravel()).item()
    print(f"  {lam:3.1f}   {e1}   {cond:.2e}           |  {E:.3e}   {c:.6f}")
