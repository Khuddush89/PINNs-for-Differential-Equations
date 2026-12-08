# Program 6.20: sum-of-exponentials (SOE) approximation of the kernel t^{-a} on
# [delta, 1] and a fast L1 scheme.  From t^{-a} = 1/Gamma(a) int e^{a x} e^{-t e^x} dx
# the trapezoidal rule with step hx on [x0, x1] gives
#   t^{-a} ~ sum_l w_l exp(-s_l t),  s_l = e^{x_l},  w_l = hx e^{a x_l}/Gamma(a).
# Fast L1: the local interval exactly, the history through the SOE modes, each
# updated in O(1) per step.  Problem: D^a u = -u, u(0) = 1, a = 0.5.
import math, time, numpy as np
from frac_lib import ml

a = 0.5; G = math.gamma
def soe(hx, delta=1e-4, x0=None, x1=None):
    x0 = math.log(1e-10)/a if x0 is None else x0     # neglected part ~ e^{a x0}/(a Gamma(a)) relative to t^-a >= 1
    x1 = math.log(40/delta) if x1 is None else x1
    x = np.arange(x0, x1 + hx/2, hx); return np.exp(x), hx*np.exp(a*x)/G(a)
tk = np.logspace(-4, 0, 2000)
print(" hx     terms   max relative error of the SOE kernel on [1e-4, 1]")
for hx in (1.0, 0.7, 0.5, 0.35):
    s, w = soe(hx); K = np.exp(-np.outer(tk, s)) @ w
    print(f" {hx:.2f}   {len(s):4d}    {np.abs(K*tk**a - 1).max():.2e}")
def l1_direct(N):
    k = 1/N; c = k**(-a)/G(2 - a); m = np.arange(N + 1); b = (m + 1)**(1 - a) - m**(1 - a)
    u = np.empty(N + 1); u[0] = 1.0; du = np.zeros(N + 1)
    for n in range(1, N + 1):
        hist = c*np.dot(b[1:n][::-1], du[1:n])        # sum_{j<n} b_{n-j} (u_j - u_{j-1})
        u[n] = (c*u[n-1] - hist)/(c + 1); du[n] = u[n] - u[n-1]
    return u
def l1_fast(N, s, w):
    k = 1/N; c = k**(-a)/G(2 - a); u = np.empty(N + 1); u[0] = 1.0
    H = np.zeros(len(s)); E = np.exp(-s*k)
    # history integral over [0, t_{n-1}] of (t_n - x)^-a u'(x), u' = (u_j - u_{j-1})/k on each interval,
    # kept as H_l(n) = int_0^{t_{n-1}} e^{-s_l (t_n - x)} u'(x) dx
    phi = (1 - E)/(s*k)*E                            # int over one interval, one step back, divided by k
    for n in range(1, N + 1):
        hist = np.dot(w, H)/G(1 - a)
        u[n] = (c*u[n-1] - hist)/(c + 1)
        H = E*H + phi*(u[n] - u[n-1])                # for the next step
    return u
print("fast L1 with SOE, hx = 0.5, delta = 1/N")
print("     N    direct L1: error   time (s)    fast L1: error   time (s)    |direct - fast|")
for N in (1000, 4000, 16000, 32000):
    s, w = soe(0.5, delta=1/N); t = np.linspace(0, 1, N + 1); ue = ml(a, -t[::N//100]**a)
    t0 = time.time(); u1 = l1_direct(N); c1 = time.time() - t0
    t0 = time.time(); u2 = l1_fast(N, s, w); c2 = time.time() - t0
    if N == 1000: print(f"  ({len(s)} exponentials for N = 1000)")
    print(f"  {N:5d}      {np.abs(u1[::N//100] - ue).max():.3e}    {c1:7.3f}       {np.abs(u2[::N//100] - ue).max():.3e}"
          f"     {c2:7.3f}       {np.abs(u1 - u2).max():.1e}")
