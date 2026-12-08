"""Generate all black-and-white figures for Chapter 1 (PDF and EPS).
Run from python_codes/chapter01:  python3 make_figures.py"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from one_step_methods import euler_step, heun_step, rk4_step, solve

OUT = os.path.join("..", "..", "figures", "chapter01")
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times", "Nimbus Roman",
    "DejaVu Serif"], "mathtext.fontset": "stix", "font.size": 9,
    "axes.labelsize": 9, "legend.fontsize": 8, "xtick.labelsize": 8,
    "ytick.labelsize": 8, "lines.linewidth": 1.0, "axes.linewidth": 0.6,
    "image.cmap": "gray", "legend.frameon": False,
    "axes.prop_cycle": matplotlib.cycler(color=["k"])})
W1, W2 = (4.0, 2.55), (6.2, 2.5)

def save(fig, name):
    fig.tight_layout()
    for ext in ("pdf", "eps"):
        fig.savefig(os.path.join(OUT, f"{name}.{ext}"))
    plt.close(fig)

# 1. Direction field for y' = x + y
fig, ax = plt.subplots(figsize=W1)
X, Y = np.meshgrid(np.linspace(-2, 1, 19), np.linspace(-2, 2, 21))
S = X + Y; L = np.sqrt(1 + S**2)
ax.quiver(X, Y, 1/L, S/L, angles="xy", pivot="mid", color="0.55",
          headwidth=0, headlength=0, headaxislength=0, scale=28, width=0.003)
x = np.linspace(-2, 1, 300)
for c, ls in zip([-1.0, 0.0, 0.5, 1.0, 2.0],
                 ["-", "--", "-.", ":", (0, (7, 2))]):
    # general solution y = C e^x - x - 1 through (0, c): C = c + 1
    ax.plot(x, (c + 1)*np.exp(x) - x - 1, "k", ls=ls, label=f"$y(0)={c:g}$")
ax.set_xlim(-2, 1); ax.set_ylim(-2, 2)
ax.set_xlabel("$x$"); ax.set_ylabel("$y$")
ax.legend(loc="lower left", frameon=True, facecolor="white",
          edgecolor="0.5", framealpha=1)
save(fig, "fig1_01_direction_field")

# 2. Euler, Heun, RK4 with h = 0.2
f = lambda x, y: x + y; ex = lambda x: 2*np.exp(x) - x - 1
fig, ax = plt.subplots(figsize=W1)
xx = np.linspace(0, 2, 200); ax.plot(xx, ex(xx), "k-", label="exact")
for step, mk, lab in [(euler_step, "s", "Euler"), (heun_step, "^", "Heun"),
                      (rk4_step, "o", "RK4")]:
    xs, ys = solve(step, f, 0.0, 1.0, 0.2, 10)
    ax.plot(xs, ys, "k" + mk + "--", ms=4, mfc="white", lw=0.6, label=lab)
ax.set_xlabel("$x$"); ax.set_ylabel("$y$"); ax.legend()
save(fig, "fig1_03_one_step_methods")

# 3. Stiff problem
fig, ax = plt.subplots(figsize=W1)
n = np.arange(0, 9); h = 0.05
ax.plot(n*h, (1 - 2.5)**n, "ks--", ms=4, mfc="white", lw=0.6,
        label="explicit Euler, $h=0.05$")
ax.plot(n*h, (1/3.5)**n, "ko-", ms=4, lw=0.6, label="implicit Euler, $h=0.05$")
xx = np.linspace(0, 0.4, 300); ax.plot(xx, np.exp(-50*xx), "k:", lw=1.4,
                                       label="exact $e^{-50x}$")
ax.set_ylim(-12, 12); ax.axhline(0, color="0.6", lw=0.4)
ax.set_xlabel("$x$"); ax.set_ylabel("$y$"); ax.legend(loc="lower left")
save(fig, "fig1_04_stiff")

# 4. Finite-difference error versus h
hs = 10.0**(-np.arange(1, 13, 0.25))
fw = np.abs((np.exp(1 + hs) - np.e)/hs - np.e)
ce = np.abs((np.exp(1 + hs) - np.exp(1 - hs))/(2*hs) - np.e)
fig, ax = plt.subplots(figsize=W1)
ax.loglog(hs, fw, "ks-", ms=3, mfc="white", label="forward difference")
ax.loglog(hs, ce, "ko--", ms=3, label="central difference")
ax.loglog(hs, 1.0e-16/hs, "k:", label=r"round-off $\sim\varepsilon/h$")
ax.set_xlabel("step size $h$"); ax.set_ylabel("absolute error")
ax.set_ylim(1e-12, 1); ax.legend(loc="lower left")
save(fig, "fig1_05_fd_error")

# 5. FD solution of the BVP
from fd_bvp import fd_solve
exb = lambda x: 2*np.sinh(x)/np.sinh(1) - x
fig, ax = plt.subplots(figsize=W1)
xx = np.linspace(0, 1, 200); ax.plot(xx, exb(xx), "k-", label="exact")
for N, mk in [(4, "s"), (8, "o")]:
    x, y = fd_solve(N)
    ax.plot(np.r_[0, x, 1], np.r_[0, y, 1], "k" + mk, ms=4, mfc="white",
            label=f"FD, $N={N}$")
ax.set_xlabel("$x$"); ax.set_ylabel("$y$"); ax.legend()
save(fig, "fig1_06_fd_bvp")

# 6. Shooting trajectories
def traj(s, N=200):
    hh = 1/N; u = np.array([4.0, s]); out = [u[0]]
    F = lambda u: np.array([u[1], 1.5*u[0]**2])
    for _ in range(N):
        k1 = F(u); k2 = F(u + hh/2*k1); k3 = F(u + hh/2*k2); k4 = F(u + hh*k3)
        u = u + hh/6*(k1 + 2*k2 + 2*k3 + k4); out.append(u[0])
    return np.linspace(0, 1, N + 1), np.array(out)
fig, ax = plt.subplots(figsize=W1)
for s, ls in [(-6, "--"), (-10, "-."), (-8.5853155, ":"), (-8.0000282, "-")]:
    x, y = traj(s); ax.plot(x, y, "k", ls=ls, label=f"$s={s:.4f}$")
ax.plot([1], [1], "ko", ms=4); ax.annotate("target $y(1)=1$", (1, 1),
        (0.55, 5.5), arrowprops=dict(arrowstyle="->", lw=0.6))
ax.set_xlabel("$x$"); ax.set_ylabel("$y(x;s)$"); ax.legend(loc="lower left")
save(fig, "fig1_07_shooting")

# 7. FTCS heat equation: stable and unstable
from heat_ftcs import ftcs, exact_hat
hat = lambda x: 1 - np.abs(2*x - 1)
fig, axs = plt.subplots(1, 2, figsize=W2, sharey=False)
for ax, k, ttl in [(axs[0], 0.004, "$r=0.4$ (stable)"),
                   (axs[1], 0.006, "$r=0.6$ (unstable)")]:
    for T, mk in [(0.0, "s"), (0.06, "^"), (0.12, "o")]:
        x, u, r = ftcs(hat, 0.1, k, T)
        xx = np.linspace(0, 1, 201)
        ax.plot(xx, exact_hat(xx, T) if T > 0 else hat(xx), "k-", lw=0.6)
        ax.plot(x, u, "k" + mk + "--", ms=3.5, mfc="white", lw=0.5,
                label=f"$t={T:g}$")
    ax.set_title(ttl, fontsize=9); ax.set_xlabel("$x$")
axs[0].set_ylabel("$u(x,t)$"); axs[0].legend(loc="upper right")
save(fig, "fig1_08_heat_ftcs")

# 8. Runge phenomenon
runge = lambda x: 1/(1 + 25*x**2)
xx = np.linspace(-1, 1, 1001)
fig, ax = plt.subplots(figsize=W1)
ax.plot(xx, runge(xx), "k-", lw=1.4, label="$f(x)=1/(1+25x^2)$")
n = 10
xe = np.linspace(-1, 1, n + 1)
xc = np.cos((2*np.arange(n + 1) + 1)*np.pi/(2*(n + 1)))
for nodes, ls, lab in [(xe, "--", "equispaced nodes"),
                       (xc, ":", "Chebyshev nodes")]:
    p = np.polyfit(nodes, runge(nodes), n)
    ax.plot(xx, np.polyval(p, xx), "k", ls=ls, label=f"$P_{{10}}$, {lab}")
ax.plot(xe, runge(xe), "ks", ms=3, mfc="white")
ax.set_ylim(-0.5, 2.0); ax.set_xlabel("$x$"); ax.legend(loc="upper center")
save(fig, "fig1_09_runge")

# 9. Bernstein polynomials of |x - 1/2|
from math import comb
def bern(fun, n, x):
    k = np.arange(n + 1)[:, None]
    B = np.array([comb(n, int(j)) for j in k.ravel()])[:, None]
    return np.sum(fun(k/n)*B*x**k*(1 - x)**(n - k), axis=0)
g = lambda x: np.abs(x - 0.5)
xx = np.linspace(0, 1, 401)
fig, ax = plt.subplots(figsize=W1)
ax.plot(xx, g(xx), "k-", lw=1.4, label=r"$f(x)=|x-\frac{1}{2}|$")
for n, ls in [(4, "--"), (16, "-."), (64, ":")]:
    ax.plot(xx, bern(g, n, xx), "k", ls=ls, label=f"$B_{{{n}}}f$")
ax.set_xlabel("$x$"); ax.legend(loc="upper center")
save(fig, "fig1_10_bernstein")

# 10. Fourier partial sums for f(x) = x
xx = np.linspace(-np.pi, np.pi, 2001)
fig, ax = plt.subplots(figsize=W1)
ax.plot(xx, xx, "k-", lw=1.4, label="$f(x)=x$")
for N, ls in [(3, "--"), (10, "-."), (40, ":")]:
    n = np.arange(1, N + 1)[:, None]
    S = np.sum(2*(-1.0)**(n + 1)/n*np.sin(n*xx), axis=0)
    ax.plot(xx, S, "k", ls=ls, label=f"$S_{{{N}}}(x)$")
ax.set_xlabel("$x$"); ax.legend(loc="upper left")
save(fig, "fig1_12_fourier")

# 11. Least squares: data fit and Legendre vs Taylor error
fig, axs = plt.subplots(1, 2, figsize=W2)
xd = np.array([0, 1, 2, 3, 4.0]); yd = np.array([1.0, 2.9, 5.1, 7.2, 8.8])
axs[0].plot(xd, yd, "ko", ms=4, mfc="white", label="data")
xx = np.linspace(-0.2, 4.2, 10)
axs[0].plot(xx, 1.02 + 1.99*xx, "k-", label="$y=1.02+1.99x$")
for xi, yi in zip(xd, yd):
    axs[0].plot([xi, xi], [yi, 1.02 + 1.99*xi], "k:", lw=0.6)
axs[0].set_xlabel("$x$"); axs[0].set_ylabel("$y$"); axs[0].legend()
t = np.linspace(-1, 1, 401)
c0, c1, c2 = np.sinh(1), 3/np.e, 2.5*(np.e - 7/np.e)
q = c0 + c1*t + c2*(1.5*t**2 - 0.5)
axs[1].plot(t, np.exp(t) - q, "k-", label="Legendre (least squares)")
axs[1].plot(t, np.exp(t) - (1 + t + t**2/2), "k--", label="Taylor at 0")
axs[1].axhline(0, color="0.6", lw=0.4)
axs[1].set_xlabel("$x$"); axs[1].set_ylabel("error $e^x-q(x)$")
axs[1].legend(loc="upper left")
save(fig, "fig1_11_least_squares")

# 12. Gradient descent and steepest descent paths
fig, axs = plt.subplots(1, 2, figsize=W2)
X, Y = np.meshgrid(np.linspace(-2.5, 2.5, 200), np.linspace(-1.3, 1.3, 200))
axs[0].contour(X, Y, X**2 + 5*Y**2, levels=[0.1, 0.5, 1.5, 3, 6, 9, 12],
               colors="0.6", linewidths=0.5)
p = np.array([2.0, 1.0]); P = [p]
for _ in range(10):
    p = p - 0.15*np.array([2*p[0], 10*p[1]]); P.append(p)
P = np.array(P); axs[0].plot(P[:, 0], P[:, 1], "ko-", ms=3, mfc="white")
axs[0].set_title(r"gradient descent, $\eta=0.15$", fontsize=9)
axs[0].set_xlabel("$x_1$"); axs[0].set_ylabel("$x_2$")
A = np.array([[3, 1], [1, 2.0]]); b = np.array([1, 1.0])
X, Y = np.meshgrid(np.linspace(-0.1, 0.5, 200), np.linspace(-0.1, 0.6, 200))
Fq = 0.5*(3*X**2 + 2*X*Y + 2*Y**2) - X - Y
axs[1].contour(X, Y, Fq, levels=np.linspace(-0.3, 0.3, 13)[1:],
               colors="0.6", linewidths=0.5)
xk = np.zeros(2); P = [xk]
for _ in range(6):
    r = b - A@xk; xk = xk + (r@r)/(r@A@r)*r; P.append(xk)
P = np.array(P); axs[1].plot(P[:, 0], P[:, 1], "ks-", ms=3, mfc="white")
axs[1].plot([0.2], [0.4], "k*", ms=7)
axs[1].set_title("steepest descent, exact line search", fontsize=9)
axs[1].set_xlabel("$x_1$"); axs[1].set_ylabel("$x_2$")
save(fig, "fig1_13_descent_paths")

# 13. Absolute stability regions
fig, ax = plt.subplots(figsize=(4.0, 3.4))
X, Y = np.meshgrid(np.linspace(-3.2, 1.2, 600), np.linspace(-3.2, 3.2, 600))
Z = X + 1j*Y
R = {"Euler": 1 + Z, "Heun (RK2)": 1 + Z + Z**2/2,
     "RK4": 1 + Z + Z**2/2 + Z**3/6 + Z**4/24}
for (lab, Rz), ls in zip(R.items(), ["--", "-.", "-"]):
    cs = ax.contour(X, Y, np.abs(Rz), levels=[1], colors="k",
                    linestyles=ls, linewidths=1.0)
    ax.plot([], [], "k", ls=ls, label=lab)
ax.contourf(X, Y, np.abs(R["Euler"]), levels=[0, 1], colors=["0.85"])
ax.axhline(0, color="0.5", lw=0.4); ax.axvline(0, color="0.5", lw=0.4)
ax.set_aspect("equal"); ax.set_xlabel(r"Re$(h\lambda)$")
ax.set_ylabel(r"Im$(h\lambda)$"); ax.legend(loc="upper left")
save(fig, "fig1_14_stability_regions")

# 14. Convergence orders
fig, ax = plt.subplots(figsize=W1)
Ns = np.array([10, 20, 40, 80, 160, 320])
for step, mk, lab in [(euler_step, "s", "Euler"), (heun_step, "^", "Heun"),
                      (rk4_step, "o", "RK4")]:
    errs = [abs(solve(step, f, 0.0, 1.0, 1/N, N)[1][-1] - (2*np.e - 2))
            for N in Ns]
    slope = np.polyfit(np.log(1/Ns), np.log(errs), 1)[0]
    ax.loglog(1/Ns, errs, "k" + mk + "-", ms=4, mfc="white",
              label=f"{lab} (fitted slope {slope:.2f})")
ax.set_xlabel("step size $h$"); ax.set_ylabel("global error at $x=1$")
ax.legend(loc="lower right")
save(fig, "fig1_15_convergence_order")

# 15. Collocation least squares (pre-PINN)
a, bq = -0.95315682, 0.31333229
xx = np.linspace(0, 1, 300)
fig, axs = plt.subplots(1, 2, figsize=W2)
axs[0].plot(xx, np.exp(-xx), "k-", label="exact $e^{-x}$")
axs[0].plot(xx, 1 + a*xx + bq*xx**2, "k--", label="trial $1+ax+bx^2$")
xc = np.linspace(0, 1, 5)
axs[0].plot(xc, 1 + a*xc + bq*xc**2, "ko", ms=4, mfc="white",
            label="collocation points")
axs[0].set_xlabel("$x$"); axs[0].set_ylabel("$y$"); axs[0].legend()
Rr = (a + 2*bq*xx) + (1 + a*xx + bq*xx**2)
axs[1].plot(xx, Rr, "k-"); axs[1].plot(xc, (a + 2*bq*xc) + (1 + a*xc + bq*xc**2),
                                      "ko", ms=4, mfc="white")
axs[1].axhline(0, color="0.6", lw=0.4)
axs[1].set_xlabel("$x$"); axs[1].set_ylabel("residual $\\mathcal{R}(x)$")
save(fig, "fig1_16_collocation")

# 16. BVP solutions of y'' + y = 0: unique / none / infinitely many
fig, ax = plt.subplots(figsize=W1)
xx = np.linspace(0, np.pi, 300)
for c, ls in [(1, "-"), (0.5, "--"), (-0.7, "-.")]:
    ax.plot(xx, c*np.sin(xx), "k", ls=ls, label=f"$y={c:g}\\sin x$")
ax.plot([0, np.pi], [0, 0], "ko", ms=4)
ax.plot([np.pi/2], [1], "ks", ms=4, mfc="white")
ax.set_xticks([0, np.pi/2, np.pi]); ax.set_xticklabels(["0", r"$\pi/2$", r"$\pi$"])
ax.set_xlabel("$x$"); ax.set_ylabel("$y$"); ax.legend(loc="lower left")
save(fig, "fig1_02_bvp_family")
print("figures written to", OUT)
