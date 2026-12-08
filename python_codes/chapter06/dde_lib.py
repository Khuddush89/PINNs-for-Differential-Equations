# Program 6.8: method of steps for delay equations y'(t) = f(t, y(t), y(t - tau)),
# y = phi on [-tau, 0]: classical RK4 with cubic Hermite interpolation of the
# stored solution for the delayed values (dense output).  Imported by the
# other delay-equation programs.
import numpy as np

def hermite(t, T, Y, F):
    """Cubic Hermite interpolant of the data (T, Y, F = Y') at t (T uniform)."""
    h = T[1] - T[0]; i = np.clip(((t - T[0])//h).astype(int), 0, len(T) - 2)
    s = (t - T[i])/h; h00 = 2*s**3 - 3*s**2 + 1; h10 = s**3 - 2*s**2 + s
    h01 = -2*s**3 + 3*s**2; h11 = s**3 - s**2
    return h00*Y[i] + h10*h*F[i] + h01*Y[i+1] + h11*h*F[i+1]

def rk4_dde(f, phi, tau, T, h):
    """RK4 for y' = f(t, y, y(t - tau)) on [0, T] with step h (tau >= h; tau/h
    need not be an integer).  Returns the grid, the solution and its derivative."""
    N = int(round(T/h)); t = h*np.arange(N + 1); y = np.empty(N + 1); F = np.empty(N + 1)
    def lag(s, n):                                   # y(s) for s <= t_n
        s = np.atleast_1d(s)
        out = np.where(s <= 0, phi(np.minimum(s, 0)), 0.0)
        m = s > 0
        if m.any(): out[m] = hermite(s[m], t[:n+1], y[:n+1], F[:n+1]) if n > 0 else y[0]
        return out[0]
    y[0] = phi(np.array([0.0]))[0]; F[0] = f(0.0, y[0], lag(-tau, 0))
    for n in range(N):
        tn = t[n]
        k1 = F[n]
        k2 = f(tn + h/2, y[n] + h/2*k1, lag(tn + h/2 - tau, n))
        k3 = f(tn + h/2, y[n] + h/2*k2, lag(tn + h/2 - tau, n))
        k4 = f(tn + h, y[n] + h*k3, lag(tn + h - tau, n))
        y[n+1] = y[n] + h/6*(k1 + 2*k2 + 2*k3 + k4)
        F[n+1] = f(tn + h, y[n+1], lag(tn + h - tau, n))      # needs tau >= h
    return t, y, F
