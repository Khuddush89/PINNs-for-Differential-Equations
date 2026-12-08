"""Generate all black-and-white figures for Chapter 6 (PDF and EPS) from
the data written by the programs in this folder (numerical_results/chapter06);
a few figures are computed here directly from closed forms.
Run:  python3 make_figures.py   (after the programs)"""
import os, math, pathlib
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from frac_lib import ml
from dde_lib import rk4_dde

HERE = pathlib.Path(__file__).resolve().parent
RES = HERE.parents[1]/"numerical_results"/"chapter06"
OUT = HERE.parents[1]/"figures"/"chapter06"
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times", "Nimbus Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 9, "axes.labelsize": 9,
    "legend.fontsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "lines.linewidth": 1.0, "axes.linewidth": 0.6, "legend.frameon": False,
    "axes.prop_cycle": matplotlib.cycler(color=["k"]), "image.cmap": "gray"})
W1, W2 = (4.0, 2.55), (6.2, 2.5)
LS = ["-", "--", ":", "-."]
load = lambda name: np.load(RES/f"{name}.npz")
have = lambda name: (RES/f"{name}.npz").exists()
txt = lambda name: (RES/f"{name}.txt").read_text().splitlines()

def save(fig, name):
    fig.tight_layout()
    for ext in ("pdf", "eps"):
        fig.savefig(OUT/f"{name}.{ext}")
    plt.close(fig)

def titles(*axes):
    for a, s in zip(axes, "abcdef"): a.set_title(f"({s})", fontsize=9)

# 01 Mittag-Leffler relaxation functions
fig, (a1, a2) = plt.subplots(1, 2, figsize=W2)
t1 = np.linspace(0, 5, 201); t2 = np.logspace(-3, 1.3, 120)
for i, al in enumerate((0.25, 0.5, 0.75, 1.0)):
    a1.plot(t1, ml(al, -t1**al), LS[i], label=fr"$\alpha = {al}$")
    a2.loglog(t2, ml(al, -t2**al), LS[i])
    if al < 1: a2.loglog(t2[t2 > 2], t2[t2 > 2]**-al/math.gamma(1 - al), ":", lw=0.7, color="0.4")
a1.set_xlabel("$t$"); a1.set_ylabel(r"$E_\alpha(-t^\alpha)$"); a1.legend()
a2.set_xlabel("$t$"); a2.set_ylim(1e-3, 1.5); titles(a1, a2); save(fig, "fig6_01_mittag_leffler")

# 02 L1 convergence (parsed from the program output)
L = txt("l1_convergence")
def block(p):
    i = [k for k, l in enumerate(L) if l.startswith(f"problem {p}")][0]
    return np.array([[float(v) for v in l.split() if "e" in v or v.isdigit()] for l in L[i + 2:i + 8]])
fig, axes = plt.subplots(1, 2, figsize=W2)
for ax, p in zip(axes, "AB"):
    B = block(p); N = B[:, 0]
    for j, (lab, m) in enumerate((("L1 uniform", "o"), ("L1 graded", "s"), ("Adams", "^"))):
        ax.loglog(N, B[:, j + 1], LS[j], marker=m, ms=3, mfc="white", label=lab)
    for sl in ((1.5,) if p == "A" else (0.5, 1.5)):
        ax.loglog(N, B[0, 1]*(N/N[0])**-sl*(0.5 if p == "A" else 1.4), ":", lw=0.7, color="0.4")
    ax.set_xlabel("$N$"); ax.set_ylabel("max error")
    ax.set_xticks([16, 32, 64, 128, 256, 512]); ax.minorticks_off()
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
axes[0].legend(); titles(*axes); save(fig, "fig6_02_l1_convergence")

# 03 errors of the L1 scheme and of the Gauss-Jacobi PINN
if have("fode_pinn"):
    D = load("fode_pinn")
    fig, axes = plt.subplots(1, 2, figsize=W2)
    for ax, k in zip(axes, ("5", "8")):
        ax.semilogy(D["tu"][1:], np.abs(D[f"l1u{k}"][1:]), "-", label="L1, $N = 100$")
        ax.semilogy(D["tt"][1:], np.abs(D[f"gj{k}"][1:]) + 1e-12, "--", label="Gauss--Jacobi PINN")
        ax.set_xlabel("$t$"); ax.set_ylabel("error")
    axes[0].legend(); titles(*axes); save(fig, "fig6_03_fode_errors")

# 04 time-fractional diffusion
if have("tfde"):
    D = load("tfde"); xs, ts = D["xs"], D["ts"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=W2)
    for i, j in enumerate((1, 10, 50)):
        a1.plot(xs[:, 0], D["Ue"][:, j], LS[i], label=f"$t = {ts[0, j]:.2f}$")
        a1.plot(xs[::5, 0], D["Up"][::5, j], "o", ms=2.5, mfc="white")
    a1.set_xlabel("$x$"); a1.set_ylabel("$u$"); a1.legend()
    im = a2.imshow(np.abs(D["Up"] - D["Ue"]).T, origin="lower", extent=(0, 1, 0, 1), aspect="auto", cmap="gray_r")
    cb = plt.colorbar(im, ax=a2, fraction=0.046, pad=0.03); cb.ax.tick_params(labelsize=7)
    cb.formatter.set_powerlimits((-2, 2)); cb.update_ticks()
    a2.set_xlabel("$x$"); a2.set_ylabel("$t$"); titles(a1, a2); save(fig, "fig6_04_tfde")

# 05 delay equation y' = -y(t - 1)
if have("dde_steps"):
    D = load("dde_steps")
    fig, (a1, a2) = plt.subplots(1, 2, figsize=W2)
    a1.plot(D["tt"], D["ye"], "-"); a1.axhline(0, lw=0.4, color="0.5")
    for k in range(1, 5): a1.axvline(k, lw=0.4, ls=":", color="0.5")
    a1.set_xlabel("$t$"); a1.set_ylabel("$y$")
    a2.semilogy(D["tt"], D["Es"] + 1e-12, "-", label="single PINN")
    a2.semilogy(D["tt"], D["Em"] + 1e-12, "--", label="method-of-steps PINN")
    a2.set_xlabel("$t$"); a2.set_ylabel("error"); a2.legend(); titles(a1, a2); save(fig, "fig6_05_dde_steps")

# 06 Hutchinson's equation
if have("dde_hutchinson"):
    D = load("dde_hutchinson")
    fig, (a1, a2) = plt.subplots(1, 2, figsize=W2)
    a1.plot(D["tt"], D["yr"], "-"); a1.axhline(1, lw=0.4, ls=":", color="0.5")
    a1.set_xlabel("$t$"); a1.set_ylabel("$y$")
    a2.semilogy(D["tt"], D["Es"] + 1e-12, "-", label="single PINN")
    a2.semilogy(D["tt"], D["Em"] + 1e-12, "--", label="method-of-steps PINN")
    a2.set_xlabel("$t$"); a2.set_ylabel("error"); a2.legend(fontsize=7); titles(a1, a2)
    save(fig, "fig6_06_hutchinson")

# 07 stability of y' = -b y(t - 1)
fig, ax = plt.subplots(figsize=W1)
for i, b in enumerate((1.0, math.pi/2, 1.7)):
    t, y, _ = rk4_dde(lambda s, y, z, b=b: -b*z, lambda s: np.ones_like(s), 1.0, 20.0, 0.01)
    ax.plot(t, y, LS[i], label=[r"$b = 1$", r"$b = \pi/2$", r"$b = 1.7$"][i])
ax.set_xlabel("$t$"); ax.set_ylabel("$y$"); ax.legend(ncol=3, loc="upper left"); ax.set_ylim(-4, 5)
save(fig, "fig6_07_dde_stability")

# 08 Volterra integro-differential equation
if have("ide_volterra"):
    D = load("ide_volterra")
    fig, (a1, a2) = plt.subplots(1, 2, figsize=W2)
    a1.plot(D["tt"], D["ye"], "-"); a1.set_xlabel("$t$"); a1.set_ylabel("$y$")
    a2.semilogy(D["tt"], D["E"] + 1e-12, "-"); a2.set_xlabel("$t$"); a2.set_ylabel("PINN error")
    titles(a1, a2); save(fig, "fig6_08_ide_volterra")

# 09 pantograph equation
if have("pantograph"):
    D = load("pantograph")
    fig, (a1, a2) = plt.subplots(1, 2, figsize=W2)
    a1.plot(D["tt"], D["ye"], "-"); a1.set_xlabel("$t$"); a1.set_ylabel("$y$")
    a2.semilogy(D["tt"], D["E"] + 1e-12, "-"); a2.set_xlabel("$t$"); a2.set_ylabel("PINN error")
    titles(a1, a2); save(fig, "fig6_09_pantograph")

# 10 iterative equations: exact solutions and the diagonal
fig, ax = plt.subplots(figsize=W1)
x = np.linspace(0, 1, 201)
ax.plot(x, x/(1 + x), "-", label=r"(A) $y = x/(1+x)$")
ax.plot(x, 0.5 + np.sin(2*x)/8, "--", label=r"(B) $y = 1/2 + (\sin 2x)/8$")
ax.plot(x, x, ":", color="0.4", label="$y = x$")
ax.set_xlabel("$x$"); ax.set_ylabel("$y$"); ax.legend(); save(fig, "fig6_10_iterative")

# 11 sum-of-exponentials approximation of t^{-1/2}
fig, ax = plt.subplots(figsize=W1)
a = 0.5; tk = np.logspace(-4, 0, 400)
for i, hx in enumerate((1.0, 0.7, 0.5)):
    xx = np.arange(math.log(1e-10)/a, math.log(40/1e-4) + hx/2, hx)
    s, w = np.exp(xx), hx*np.exp(a*xx)/math.gamma(a)
    ax.loglog(tk, np.abs((np.exp(-np.outer(tk, s)) @ w)*tk**a - 1) + 1e-17, LS[i], label=f"$h_x = {hx}$ ({len(s)} terms)")
ax.set_xlabel("$t$"); ax.set_ylabel("relative error"); ax.legend(fontsize=7); save(fig, "fig6_11_soe")
print("figures written to", OUT)
