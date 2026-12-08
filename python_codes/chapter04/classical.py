# Program 4.2: classical reference solvers used for comparison in
# Chapter 4: explicit Euler, classical RK4, finite differences for
# linear two-point BVPs and shooting with RK4 and the secant method.
import numpy as np

def euler(f, t0, y0, T, n):
    """n steps of explicit Euler for y' = f(t, y); returns t, Y."""
    h = (T - t0)/n; t = t0 + h*np.arange(n + 1)
    Y = np.zeros((n + 1, np.size(y0))); Y[0] = y0
    for k in range(n):
        Y[k + 1] = Y[k] + h*np.asarray(f(t[k], Y[k]))
    return t, Y

def rk4(f, t0, y0, T, n):
    """n steps of the classical fourth-order Runge-Kutta method."""
    h = (T - t0)/n; t = t0 + h*np.arange(n + 1)
    Y = np.zeros((n + 1, np.size(y0))); Y[0] = y0
    for k in range(n):
        y = Y[k]
        k1 = np.asarray(f(t[k], y))
        k2 = np.asarray(f(t[k] + h/2, y + h/2*k1))
        k3 = np.asarray(f(t[k] + h/2, y + h/2*k2))
        k4 = np.asarray(f(t[k] + h, y + h*k3))
        Y[k + 1] = y + h/6*(k1 + 2*k2 + 2*k3 + k4)
    return t, Y

def fd_bvp(p, q, f, a, b, alpha, beta, n):
    """Central differences for -u'' + p(x) u' + q(x) u = f(x) on [a, b],
    u(a) = alpha, u(b) = beta, with n subintervals; returns x, U."""
    h = (b - a)/n; x = a + h*np.arange(n + 1); xi = x[1:-1]
    lo = -1/h**2 - p(xi)/(2*h); di = 2/h**2 + q(xi); up = -1/h**2 + p(xi)/(2*h)
    A = np.diag(di) + np.diag(lo[1:], -1) + np.diag(up[:-1], 1)
    rhs = f(xi).astype(float)
    rhs[0] -= lo[0]*alpha; rhs[-1] -= up[-1]*beta
    U = np.empty(n + 1); U[0], U[-1] = alpha, beta
    U[1:-1] = np.linalg.solve(A, rhs)
    return x, U

def shoot(F, a, b, alpha, beta, s0, s1, n=200, tol=1e-12, maxit=50):
    """Shooting for u'' = F(x, u, u'), u(a) = alpha, u(b) = beta: find the
    slope s = u'(a) by the secant method, each trial integrated by RK4."""
    f = lambda x, y: np.array([y[1], F(x, y[0], y[1])])
    miss = lambda s: rk4(f, a, [alpha, s], b, n)[1][-1, 0] - beta
    m0, m1 = miss(s0), miss(s1)
    for it in range(1, maxit + 1):
        s0, s1, m0 = s1, s1 - m1*(s1 - s0)/(m1 - m0), m1
        m1 = miss(s1)
        if abs(m1) < tol: break
    x, Y = rk4(f, a, [alpha, s1], b, n)
    return x, Y[:, 0], s1, it

if __name__ == "__main__":
    f = lambda t, y: -y
    for n in (10, 20, 40):
        te, Ye = euler(f, 0, 1.0, 1, n); tr, Yr = rk4(f, 0, 1.0, 1, n)
        print(f"n = {n:2d}: Euler error {abs(Ye[-1, 0] - np.exp(-1)):.3e}, "
              f"RK4 error {abs(Yr[-1, 0] - np.exp(-1)):.3e}")
    x, U = fd_bvp(lambda x: 0*x, lambda x: 0*x, lambda x: np.pi**2*np.sin(np.pi*x),
                  0, 1, 0, 0, 50)
    print(f"FD, -u'' = pi^2 sin(pi x), n = 50: max error "
          f"{np.abs(U - np.sin(np.pi*x)).max():.3e}")
    x, U, s, it = shoot(lambda x, u, v: -np.pi**2*np.sin(np.pi*x), 0, 1, 0, 0, 0.0, 1.0)
    print(f"shooting: slope u'(0) = {s:.10f} (exact pi) after {it} secant steps")
