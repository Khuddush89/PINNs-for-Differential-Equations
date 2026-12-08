"""Generate all black-and-white figures for Chapter 5 (PDF and EPS) from
the data written by the programs in this folder (numerical_results/chapter05).
Run:  python3 make_figures.py   (after the programs)"""
import os, math, pathlib
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = pathlib.Path(__file__).resolve().parent
RES = HERE.parents[1]/"numerical_results"/"chapter05"
OUT = HERE.parents[1]/"figures"/"chapter05"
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

def save(fig, name):
    fig.tight_layout()
    for ext in ("pdf", "eps"):
        fig.savefig(OUT/f"{name}.{ext}")
    plt.close(fig)

def label(ax, s, color="k"):
    ax.text(0.02, 0.96, s, transform=ax.transAxes, va="top", fontsize=9, color=color)

def field(ax, Z, extent, title=None):
    im = ax.imshow(Z.T, origin="lower", extent=extent, aspect="auto", cmap="gray")
    cb = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.03); cb.ax.tick_params(labelsize=7)
    cb.formatter.set_powerlimits((-2, 2)); cb.update_ticks()
    return im

# 01 Poisson errors, soft and hard
if have("poisson_compare_data"):
    D = load("poisson_compare_data")
    fig, (a1, a2) = plt.subplots(1, 2, figsize=W2)
    field(a1, D["soft"], (0, 1, 0, 1)); field(a2, D["hard"], (0, 1, 0, 1))
    for a, s in ((a1, "(a)"), (a2, "(b)")):
        a.set_xlabel("$x$"); a.set_ylabel("$y$"); a.set_title(s, fontsize=9)
    save(fig, "fig5_01_poisson")

# 02 heat equation
if have("heat_compare_data"):
    D = load("heat_compare_data"); x, t = D["x"], D["t"]
    ex = lambda tv: np.exp(-np.pi**2*tv)*np.sin(np.pi*x) + np.exp(-16*np.pi**2*tv)*np.sin(4*np.pi*x)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=W2)
    for i, j in enumerate((0, 1, 4, 40)):
        a1.plot(x, ex(t[j]), color="0.72", lw=2.2)
        a1.plot(x, D["U"][:, j], LS[i], label=f"$t={t[j]:.3g}$")
    a1.set_xlabel("$x$"); a1.legend(loc="lower left", fontsize=7)
    a2.semilogy(t[1:], np.abs(D["E"]).max(0)[1:]); a2.set_ylim(1e-4, 1e-1)
    a2.set_xlabel("$t$"); a2.set_ylabel("max error")
    label(a1, "(a)"); label(a2, "(b)"); save(fig, "fig5_02_heat")
# 03 advection, beta = 30
if have("advection_data"):
    D = load("advection_data"); x = np.linspace(0, 2*np.pi, 101); t = np.linspace(0, 1, 101)
    E = np.sin(x[:, None] - 30*t[None, :])
    fig, axs = plt.subplots(1, 3, figsize=(6.2, 2.2), sharey=True)
    for a, Z, s in zip(axs, (E, D["U_soft"], D["U_march"]), ("(a)", "(b)", "(c)")):
        a.imshow(Z.T, origin="lower", extent=(0, 2*np.pi, 0, 1), aspect="auto", cmap="gray", vmin=-1, vmax=1)
        a.set_xlabel("$x$"); a.set_title(s, fontsize=9)
    axs[0].set_ylabel("$t$"); save(fig, "fig5_03_advection")
# 04 wave
if have("wave_data"):
    D = load("wave_data")
    fig, (a1, a2) = plt.subplots(1, 2, figsize=W2)
    for a, Z, T, s in ((a1, D["E1"], 1, "(a)"), (a2, D["E4"], 4, "(b)")):
        field(a, np.abs(Z), (0, 1, 0, T)); a.set_title(s, fontsize=9)
        a.set_xlabel("$x$"); a.set_ylabel("$t$")
    save(fig, "fig5_04_wave")

# 05 L-shape
if have("laplace_lshape_data"):
    E = load("laplace_lshape_data")["E"]; g = np.linspace(-1, 1, 201)
    GX, GY = np.meshgrid(g, g, indexing="ij")
    th = np.mod(np.arctan2(GY, GX), 2*np.pi); U = np.hypot(GX, GY)**(2/3)*np.sin(2*th/3)
    U[(GX >= 0) & (GY <= 0)] = np.nan
    fig, (a1, a2) = plt.subplots(1, 2, figsize=W2)
    cm = matplotlib.colormaps["gray"].copy(); cm.set_bad("white")
    for a, Z, s in ((a1, U, "(a)"), (a2, E, "(b)")):
        im = a.imshow(Z.T, origin="lower", extent=(-1, 1, -1, 1), cmap=cm)
        cb = plt.colorbar(im, ax=a, fraction=0.046, pad=0.03); cb.ax.tick_params(labelsize=7)
        a.set_xlabel("$x$"); a.set_ylabel("$y$"); a.set_title(s, fontsize=9)
    save(fig, "fig5_05_lshape")
# 06 Burgers
if have("burgers_data"):
    D = load("burgers_data"); x, t = D["x"], D["t"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=W2)
    for i, tv in enumerate((0.25, 0.5, 1.0)):
        j = int(round(50*tv))
        a1.plot(x, D["Uex"][:, j], color="0.72", lw=2.4)
        a1.plot(x, D["U"][:, j], LS[i], label=f"$t={tv:g}$")
    a1.set_xlabel("$x$"); a1.legend(loc="upper right")
    a2.semilogy(x, np.abs(D["U"][:, -1] - D["Uex"][:, -1]) + 1e-12)
    a2.set_xlabel("$x$"); a2.set_ylabel("error at $t=1$"); a2.set_ylim(1e-7, 1e-1)
    label(a1, "(a)"); label(a2, "(b)"); save(fig, "fig5_06_burgers")
# 07 NLS
if have("schrodinger_data"):
    D = load("schrodinger_data"); x, t = D["x"], D["t"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=W2)
    for a, Z, s in ((a1, D["H"], "(a)"), (a2, np.abs(D["H"] - D["Hex"]), "(b)")):
        field(a, Z, (x[0], x[-1], t[0], t[-1])); a.set_title(s, fontsize=9)
        a.set_xlabel("$x$"); a.set_ylabel("$t$")
    save(fig, "fig5_07_nls")
# 08 Kovasznay
if have("kovasznay_data"):
    D = load("kovasznay_data")
    fig, (a1, a2) = plt.subplots(1, 2, figsize=W2)
    for a, Z, s in ((a1, D["U"], "(a)"), (a2, np.abs(D["EU"]), "(b)")):
        field(a, Z, (-0.5, 1.0, -0.5, 1.5)); a.set_title(s, fontsize=9)
        a.set_xlabel("$x$"); a.set_ylabel("$y$")
    save(fig, "fig5_08_kovasznay")
# 09 sampling study and 10 high-dimensional Poisson (parsed from the program outputs)
txt = lambda name: (RES/f"{name}.txt").read_text().splitlines() if (RES/f"{name}.txt").exists() else []
rows = [l.split() for l in txt("sampling_study")[1:] if l.strip()]
if rows:
    fig, (a1, a2) = plt.subplots(1, 2, figsize=W2)
    for i, name in enumerate(("grid", "random", "Sobol")):
        R = [(int(r[0]), float(r[2]), float(r[3]), float(r[4])) for r in rows if r[1] == name]
        n = [r[0] for r in R]
        a1.loglog(n, [r[2] for r in R], LS[i], marker="os^"[i], ms=3, mfc="white", label=name)
        a2.loglog(n, [r[3] for r in R], LS[i], marker="os^"[i], ms=3, mfc="white", label=name)
    a1.set_xlabel("collocation points"); a1.set_ylabel("test residual"); a1.legend()
    a2.set_xlabel("collocation points"); a2.set_ylabel("max error")
    a1.set_title("(a)", fontsize=9); a2.set_title("(b)", fontsize=9); save(fig, "fig5_09_sampling")
L = txt("poisson_highdim")
if L:
    P = [l.split() for l in L[1:5]]; F = [l.split() for l in L[6:9]]
    fig, ax = plt.subplots(figsize=W1)
    ax.semilogy([int(r[0]) for r in P], [float(r[3]) for r in P], "-o", ms=3, mfc="white", label="PINN")
    ax.semilogy([int(r[0]) for r in F], [float(r[2]) for r in F], "--s", ms=3, mfc="white",
                label="finite differences")
    ax.set_xlabel("dimension $d$"); ax.set_ylabel("max error"); ax.set_xticks([2, 3, 4, 8, 16]); ax.legend()
    save(fig, "fig5_10_highdim")
print("figures written to", OUT)
