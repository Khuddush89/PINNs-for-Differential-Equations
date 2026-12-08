# Program 6.4: the fractional Riccati equation D^a u = 1 - u^2, u(0) = 0, on
# [0, 1] (for a = 1 the solution is tanh t).  The solution is a power series
# in s = t^a, but the series does not converge up to t = 1 for a = 0.5.
# Reference: collocation with the polynomial u = sum_{k=1}^K c_k s^k at K
# Chebyshev points in s, using D^a t^{ka} = Gamma(ka+1)/Gamma((k-1)a+1) t^{(k-1)a},
# solved by Newton's method in 50-digit arithmetic.  Compared: the Adams
# predictor-corrector and a Gauss-Jacobi PINN in s with u = s N(s).
import math, time, numpy as np, torch, mpmath
from frac_lib import adams_pc, jacobi01, mlp, train, d

def colloc(a, K):
    """Coefficients c_1..c_K of the power-series collocation solution."""
    with mpmath.workdps(50):
        a = mpmath.mpf(a)
        S = [(1 - mpmath.cos(mpmath.pi*(j + mpmath.mpf(1)/2)/K))/2 for j in range(K)]
        G = [mpmath.gamma(k*a + 1)/mpmath.gamma((k - 1)*a + 1) for k in range(1, K + 1)]
        c = mpmath.matrix(K, 1)
        for it in range(30):
            F = mpmath.matrix(K, 1); Jm = mpmath.matrix(K, K)
            for j, sj in enumerate(S):
                u = sum(c[k-1]*sj**k for k in range(1, K + 1))
                F[j] = sum(c[k-1]*G[k-1]*sj**(k-1) for k in range(1, K + 1)) - 1 + u*u
                for k in range(1, K + 1): Jm[j, k-1] = G[k-1]*sj**(k-1) + 2*u*sj**k
            dc = mpmath.lu_solve(Jm, -F); c += dc
            if mpmath.norm(dc) < mpmath.mpf(10)**-40: break
        return c
def series(c, s):
    with mpmath.workdps(50):
        return np.array([float(sum(c[k-1]*mpmath.mpf(float(x))**k for k in range(1, len(c) + 1))) for x in s])
def taylor_sum(a, K):
    """Partial sum at s = 1 of the series from the recursion for c_{k+1}."""
    with mpmath.workdps(40):
        a = mpmath.mpf(a); c = [mpmath.mpf(0)]
        for k in range(K):
            conv = sum(c[i]*c[k - i] for i in range(k + 1))
            c.append(mpmath.gamma(k*a + 1)/mpmath.gamma((k + 1)*a + 1)*((1 if k == 0 else 0) - conv))
        return float(sum(c))
print("partial sums of the power series at t = 1, alpha = 0.5:")
print("   ", ", ".join(f"S_{K} = {taylor_sum(0.5, K):.3e}" for K in (20, 40, 60)))
tt = np.linspace(0, 1, 201)
for a in (0.5, 0.75):
    c40, c30 = colloc(a, 40), colloc(a, 30); ref = series(c40, tt**a)
    print(f"alpha = {a}: collocation K = 40 vs K = 30: {np.abs(ref - series(c30, tt**a)).max():.1e}, u(1) = {ref[-1]:.10f}")
    for N in (64, 256, 1024):
        t, y = adams_pc(a, lambda t, y: 1 - y*y, 0.0, 1.0, N)
        print(f"   Adams PC, N = {N:4d}:      max error {np.abs(y - series(c40, t**a)).max():.3e}")
    sq, wq = jacobi01(20, -a, a - 1); sq, wq = torch.tensor(sq), torch.tensor(wq)
    tc = torch.linspace(0, 1, 101)[1:].reshape(-1, 1); c = a/math.gamma(1 - a)
    net = mlp(seed=0); u = lambda s: s*net(s)
    def loss():
        S = (tc**a*sq**a).reshape(-1, 1).requires_grad_(True)
        g = d(u(S), S).reshape(len(tc), -1)
        U = u(tc**a)
        return torch.mean((c*(g @ wq).reshape(-1, 1) - 1 + U*U)**2)
    t0 = time.time(); h = train(net.parameters(), loss)
    with torch.no_grad(): ug = u(torch.tensor(tt**a).reshape(-1, 1)).numpy().ravel()
    print(f"   Gauss-Jacobi PINN:        max error {np.abs(ug - ref).max():.3e}"
          f" (final loss {h[-1]:.2e}, {time.time() - t0:.0f} s)")
