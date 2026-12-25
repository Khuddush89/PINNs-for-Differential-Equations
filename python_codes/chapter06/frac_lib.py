# Program 6.1: a small library for nonlocal equations.  Mittag-Leffler
# function, L1 and Grunwald-Letnikov weights, Gauss-Jacobi rules, the
# fractional Adams predictor-corrector, and small networks trained by
# Adam followed by L-BFGS.  Imported by the other Chapter 6 programs.
import math, warnings, numpy as np, mpmath
from scipy.special import erfcx, roots_jacobi
try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    torch = None  # Special functions and numerical checks need no network.
else:
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(1)

def ml(alpha, z, beta=1.0):
    """Evaluate E_{alpha,beta} for the real arguments used in this chapter."""
    values = np.atleast_1d(np.asarray(z, dtype=float))
    if alpha <= 0 or beta <= 0 or not np.isfinite(values).all():
        raise ValueError("Use positive alpha and beta and finite real arguments.")
    if alpha == 0.5 and beta == 1:
        return erfcx(-values)  # E_{1/2}(z) = exp(z*z) erfc(-z)
    if alpha == 1 and beta == 1:
        return np.exp(values)
    result = np.empty_like(values)
    for index, value in np.ndenumerate(values):
        # Terms can grow roughly as exp(|z|**(1/alpha)) before cancelling.
        scale = abs(float(value))**(1 / alpha)
        if scale > 500:
            raise ValueError("Series outside its working range; use a contour method.")
        digits = max(60, math.ceil(scale / math.log(10)) + 35)
        with mpmath.workdps(digits):
            a, b, zz = map(mpmath.mpf, (alpha, beta, float(value)))
            total = mpmath.mpf(0)
            for k in range(math.ceil((8*scale + 300) / alpha) + 30):
                term = zz**k * mpmath.rgamma(a*k + b)
                total += term
                if a*k + b > scale + 2 and abs(term) < mpmath.mpf('1e-32'):
                    break
            else:
                raise ArithmeticError("Mittag-Leffler series did not converge.")
            result[index] = float(total)
    return result

def l1_matrix(alpha, t):
    """Matrix A with (A u)_n = L1 approximation of the Caputo derivative
    of order 0 < alpha < 1 at t_n, for values u_0..u_N on the (possibly
    non-uniform) grid t; row 0 is zero."""
    N = len(t) - 1; A = np.zeros((N + 1, N + 1)); g = math.gamma(2 - alpha)
    for n in range(1, N + 1):
        for j in range(1, n + 1):
            c = ((t[n] - t[j-1])**(1 - alpha) - (t[n] - t[j])**(1 - alpha))/((t[j] - t[j-1])*g)
            A[n, j] += c; A[n, j-1] -= c
    return A

def gl_weights(alpha, n):
    """Grunwald-Letnikov weights g_j = (-1)^j binom(alpha, j), j = 0..n."""
    g = np.empty(n + 1); g[0] = 1.0
    for j in range(1, n + 1): g[j] = g[j-1]*(1 - (alpha + 1)/j)
    return g

def jacobi01(n, a, b):
    """Gauss-Jacobi rule on [0, 1] for the weight (1 - s)^a s^b."""
    with warnings.catch_warnings():             # harmless 0/0 in scipy when a + b = -1
        warnings.simplefilter("ignore"); x, w = roots_jacobi(n, a, b)
    return (x + 1)/2, w/2**(a + b + 1)

def adams_pc(alpha, f, y0, T, N):
    """Fractional Adams predictor-corrector (Diethelm-Ford-Freed) for the
    Caputo problem D^alpha y = f(t, y), y(0) = y0, 0 < alpha < 1,
    with N uniform steps on [0, T]."""
    h = T/N; t = h*np.arange(N + 1); y = np.empty(N + 1); y[0] = y0; F = np.empty(N + 1)
    F[0] = f(t[0], y0); ga1, ga2 = math.gamma(alpha + 1), math.gamma(alpha + 2)
    for n in range(N):
        j = np.arange(n + 1)
        b = (n + 1 - j)**alpha - (n - j)**alpha
        yp = y0 + h**alpha/ga1*np.dot(b, F[:n+1])
        a = (n - j + 2.0)**(alpha + 1) + (n - j + 0.0)**(alpha + 1) - 2*(n - j + 1.0)**(alpha + 1)
        a[0] = n**(alpha + 1) - (n - alpha)*(n + 1)**alpha
        y[n+1] = y0 + h**alpha/ga2*(f(t[n+1], yp) + np.dot(a, F[:n+1]))
        F[n+1] = f(t[n+1], y[n+1])
    return t, y

def require_torch():
    if torch is None:
        raise ImportError("Install PyTorch to use the neural network routines.")

def mlp(n_in=1, n_out=1, width=20, depth=3, seed=0):
    """Fully connected tanh network n_in -> width x depth -> n_out."""
    require_torch()
    torch.manual_seed(seed)
    layers, d = [], n_in
    for _ in range(depth):
        layers += [torch.nn.Linear(d, width), torch.nn.Tanh()]; d = width
    layers.append(torch.nn.Linear(d, n_out))
    return torch.nn.Sequential(*layers)

def train(params, loss_fn, adam=2000, lr=1e-3, lbfgs=1000):
    """Adam then L-BFGS; returns the loss history (one entry per evaluation)."""
    require_torch()
    params, hist = list(params), []
    opt = torch.optim.Adam(params, lr=lr)
    for _ in range(adam):
        opt.zero_grad(); L = loss_fn(); L.backward(); opt.step(); hist.append(L.item())
    if lbfgs:
        opt = torch.optim.LBFGS(params, lr=1.0, max_iter=lbfgs, tolerance_grad=1e-12,
                                tolerance_change=1e-15, history_size=50,
                                line_search_fn="strong_wolfe")
        def closure():
            opt.zero_grad(); L = loss_fn(); L.backward(); hist.append(L.item()); return L
        opt.step(closure)
    return hist

def d(u, t):
    """Derivative of the column u with respect to the column t."""
    require_torch()
    return torch.autograd.grad(u.sum(), t, create_graph=True)[0]

if __name__ == "__main__":
    # self-tests: E_1(z) = e^z, E_2(-z^2) = cos z, L1 and Gauss-Jacobi on t^2
    print(f"E_1(1) - e         = {ml(1, 1.0)[0] - math.e:.1e}")
    print(f"E_2(-4) - cos 2    = {ml(2, -4.0)[0] - math.cos(2):.1e}")
    al = 0.5; t = np.linspace(0, 1, 101); A = l1_matrix(al, t)
    ex = 2/math.gamma(3 - al)                       # Caputo derivative of t^2 at t = 1
    print(f"L1, N = 100, D^0.5 t^2 at t = 1: error {abs((A @ t**2)[-1] - ex):.3e}")
    s, w = jacobi01(8, -al, 0.0)                    # D^a u(1) = int_0^1 (1-s)^-a u'(s) ds / Gamma(1-a)
    print(f"Gauss-Jacobi, 8 nodes:           error {abs(np.dot(w, 2*s)/math.gamma(1 - al) - ex):.1e}")
