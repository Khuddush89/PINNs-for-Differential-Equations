"""Generate all black-and-white figures for Chapter 4 (PDF and EPS) from
the data written by the programs in this folder (numerical_results/chapter04).
Run:  python3 make_figures.py   (after the programs)"""
import os, re, math, pathlib
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch

HERE = pathlib.Path(__file__).resolve().parent
RES = HERE.parents[1]/"numerical_results"/"chapter04"
OUT = HERE.parents[1]/"figures"/"chapter04"
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times", "Nimbus Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 9, "axes.labelsize": 9,
    "legend.fontsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "lines.linewidth": 1.0, "axes.linewidth": 0.6, "legend.frameon": False,
    "axes.prop_cycle": matplotlib.cycler(color=["k"])})
W1, W2 = (4.0, 2.55), (6.2, 2.5)
LS = ["-", "--", ":", "-."]
load = lambda name: np.load(RES/f"{name}.npz")
txt = lambda name: open(RES/f"{name}.txt").read()

def save(fig, name):
    fig.tight_layout()
    for ext in ("pdf", "eps"):
        fig.savefig(OUT/f"{name}.{ext}")
    plt.close(fig)

def label(ax, s):
    ax.text(0.02, 0.96, s, transform=ax.transAxes, va="top", fontsize=9)

# 01 decay family
D = load("decay_data")
fig, (a1, a2) = plt.subplots(1, 2, figsize=W2)
for i, k in enumerate((1, 10, 50)):
    a1.semilogy(D["t"], np.abs(D[f"k{k}"]) + 1e-16, LS[i], label=f"$k={k}$")
    a2.semilogy(D[f"hist{k}"], LS[i], label=f"$k={k}$")
a1.set_xlabel("$t$"); a1.set_ylabel(r"$|u_\theta-e^{-kt}|$"); a1.set_ylim(1e-10, 1e-2); a1.legend(loc="lower right")
a2.axvline(3000, color="k", lw=0.5, ls=":"); a2.text(2950, 1e-13, "L-BFGS", fontsize=8, ha="right")
a2.set_xlabel("loss evaluation"); a2.set_ylabel("loss"); a2.legend(loc="upper right")
label(a1, "(a)"); label(a2, "(b)"); save(fig, "fig4_01_decay")

# 02 linear first-order
D = load("linear_first_order_data"); t = D["t"]; ue = 0.5 + 0.5*np.exp(-t**2)
fig, (a1, a2) = plt.subplots(1, 2, figsize=W2)
a1.plot(t, D["u"], "-", label="PINN"); a1.plot(t[::20], ue[::20], "o", ms=3, mfc="none", label="exact")
a1.set_xlabel("$t$"); a1.set_ylabel("$u$"); a1.legend()
a2.plot(t, D["u"] - ue); a2.set_xlabel("$t$"); a2.set_ylabel("error")
a2.ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
label(a1, "(a)"); label(a2, "(b)"); save(fig, "fig4_02_linear_first_order")

# 03 second-order formulations
D = load("second_order_data")
fig, ax = plt.subplots(figsize=W1)
for i, (k, lab) in enumerate((("second-order_soft", "second order, soft"),
                              ("second-order_hard", "second order, hard"),
                              ("system_soft", "system, soft"), ("system_hard", "system, hard"))):
    ax.semilogy(D["t"], np.abs(D[k]) + 1e-12, LS[i], label=lab)
ax.set_xlabel("$t$"); ax.set_ylabel("$|u_\\theta-u|$"); ax.set_ylim(1e-11, 1e-2)
ax.legend(ncol=2, loc="lower right"); save(fig, "fig4_03_second_order")

# 04 oscillator over several periods
D = load("oscillator_periods_data")
fig, (a1, a2) = plt.subplots(1, 2, figsize=W2)
for ax, T in ((a1, 2), (a2, 8)):
    t = np.linspace(0, T, 100*T + 1)
    ax.plot(t, np.cos(2*np.pi*t), ":", label="exact"); ax.plot(t, D[f"u{T}"], "-", label="PINN")
    ax.set_xlabel("$t$"); ax.set_ylabel("$u$"); ax.set_ylim(-1.3, 1.6)
    ax.legend(loc="upper right", ncol=2)
label(a1, "(a) $T=2$"); label(a2, "(b) $T=8$"); save(fig, "fig4_04_oscillator")

# 05 logistic and Riccati
D = load("nonlinear_ivp_data")
fig, (a1, a2) = plt.subplots(1, 2, figsize=W2)
t = np.linspace(0, 10, 401)
a1.plot(t, 1/(1 + 9*np.exp(-t)), ":", label="exact")
a1.plot(t, D["logistic_plain"], "--", label="plain")
a1.plot(t, D["logistic_causal"], "-", label="causal")
a1.set_xlabel("$t$"); a1.set_ylabel("$u$"); a1.legend(loc="center right")
t = np.linspace(0, 1.55, 400); a2.plot(t, np.tan(t), color="0.72", lw=2.2, label=r"$\tan t$")
for i, T in enumerate((1.4, 1.5, 1.55)):
    t = np.linspace(0, T, 401)
    a2.plot(t, D[f"ric{int(100*T)}"], LS[i], label=f"PINN, $T={T}$")
a2.set_ylim(0, 50); a2.set_xlabel("$t$"); a2.set_ylabel("$u$"); a2.legend(loc="upper left", bbox_to_anchor=(0.0, 0.88))
label(a1, "(a)"); label(a2, "(b)"); save(fig, "fig4_05_nonlinear_ivp")

# 06 time-marching schematic
fig, ax = plt.subplots(figsize=(5.6, 1.5)); ax.set_axis_off()
ax.set_xlim(-0.3, 8.6); ax.set_ylim(-0.9, 1.3)
ax.plot([0, 8], [0, 0], "k", lw=0.8)
for k in range(4):
    x0 = 2*k
    ax.plot([x0, x0], [-0.12, 0.12], "k", lw=0.8)
    ax.text(x0 + 1, 0.35, f"PINN {k + 1}", ha="center", fontsize=8.5)
    ax.text(x0, -0.45, f"$t_{k}$", ha="center", fontsize=8.5)
    if k < 3:
        ax.add_patch(FancyArrowPatch((x0 + 1.6, 0.7), (x0 + 2.4, 0.7), arrowstyle="-|>",
                                     mutation_scale=8, lw=0.7, color="k",
                                     connectionstyle="arc3,rad=-0.4"))
        ax.text(x0 + 2, 1.1, r"$u(t_{%d}),\,u'(t_{%d})$" % (k + 1, k + 1), ha="center", fontsize=7.5)
ax.plot([8, 8], [-0.12, 0.12], "k", lw=0.8); ax.text(8, -0.45, "$t_4=T$", ha="center", fontsize=8.5)
save(fig, "fig4_06_marching_schematic")

# 07 time marching result
D = load("time_marching_data"); P = load("oscillator_periods_data")
fig, (a1, a2) = plt.subplots(1, 2, figsize=W2)
a1.plot(D["t"], D["u"], "-", label="marching PINN"); a1.plot(D["t"][::10], np.cos(2*np.pi*D["t"][::10]), "o", ms=2.2, mfc="none", label="exact")
a1.set_xlabel("$t$"); a1.set_ylabel("$u$"); a1.set_ylim(-1.3, 1.7); a1.legend(loc="upper right", ncol=2)
a2.semilogy(D["t"], np.abs(D["u"] - np.cos(2*np.pi*D["t"])) + 1e-12, "-", label="marching")
t8 = np.linspace(0, 8, 801); a2.semilogy(t8, np.abs(P["u8"] - np.cos(2*np.pi*t8)) + 1e-12, ":", label="single PINN")
a2.set_xlabel("$t$"); a2.set_ylabel("error"); a2.set_ylim(1e-8, 10); a2.legend(loc="lower right")
label(a1, "(a)"); label(a2, "(b)"); save(fig, "fig4_07_time_marching")

# 08 pendulum
D = load("pendulum_data")
fig, ax = plt.subplots(figsize=W1)
ax.plot(D["t1"], D["ref"], color="0.72", lw=2.2, label="reference")
ax.plot(D["t1"], D["u1"], "--", label="single PINN")
ax.plot(D["t2"], D["u2"], "-", label="time marching")
ax.plot(D["t1"], D["lin"], ":", label=r"$2.5\cos t$")
ax.set_xlabel("$t$"); ax.set_ylabel(r"$\vartheta$"); ax.set_ylim(-3.2, 4.4)
ax.legend(ncol=2, loc="upper center"); save(fig, "fig4_08_pendulum")

# 09 linear BVP
D = load("bvp_linear_data")
fig, (a1, a2) = plt.subplots(1, 2, figsize=W2)
a1.plot(D["x"], D["ea"], "-", label="Dirichlet, hard"); a1.plot(D["x"], D["eb"], "--", label="Robin, soft")
a1.set_xlabel("$x$"); a1.set_ylabel("error"); a1.ticklabel_format(axis="y", style="sci", scilimits=(0, 0)); a1.legend()
rows = re.findall(r"^\s+(\d+)\s+0\.\d+\s+([\d.e+-]+)", txt("bvp_linear"), re.M)
n = np.array([int(r[0]) for r in rows]); e = np.array([float(r[1]) for r in rows])
a2.loglog(1/n, e, "o-", ms=3, mfc="none", label="FD")
a2.loglog(1/n, e[0]*(n[0]/n)**2, ":", label="slope 2")
pinn = float(re.search(r"\(a\) Dirichlet, hard:.*max error ([\d.e+-]+)", txt("bvp_linear")).group(1))
a2.axhline(pinn, ls="--", lw=0.8, label="PINN (51 points)")
a2.set_xlabel("$h$"); a2.set_ylabel("max error"); a2.legend(loc="lower right")
label(a1, "(a)"); label(a2, "(b)"); save(fig, "fig4_09_bvp_linear")

# 10 convection-diffusion
D = load("convection_diffusion_data"); x = D["x"]
fig, ax = plt.subplots(figsize=W1)
for i, eps in enumerate((0.1, 0.02, 0.005)):
    ue = np.expm1(x/eps)/np.expm1(1/eps)
    ax.plot(x, ue, color="0.75", lw=2.2)
    ax.plot(x, D[f"u{int(1000*eps)}"], LS[i], label=f"PINN, $\\varepsilon={eps}$")
ax.set_xlabel("$x$"); ax.set_ylabel("$u$"); ax.set_xlim(0.5, 1.0); ax.set_ylim(-0.6, 1.1)
ax.legend(loc="upper left"); save(fig, "fig4_10_convection_diffusion")

# 11 Bratu
D = load("bratu_data")
fig, (a1, a2) = plt.subplots(1, 2, figsize=W2)
th = np.linspace(0.01, 20, 800); lam = th**2/(2*np.cosh(th/4)**2)
a1.plot(lam, 2*np.log(np.cosh(th/4)), "-"); a1.axvline(1.0, ls=":", lw=0.7)
a1.set_xlabel(r"$\lambda$"); a1.set_ylabel(r"$u(1/2)$")
x = D["x"]
for i, thv in enumerate((1.51716460, 10.93870277)):
    u = -2*np.log(np.cosh((x - 0.5)*thv/2)/np.cosh(thv/4))
    a2.plot(x, u, LS[i], label=f"branch {i + 1}")
a2.plot(x[::20], D["pinn_default"][::20], "o", ms=3, mfc="none", label="PINN")
a2.set_xlabel("$x$"); a2.set_ylabel("$u$"); a2.legend(loc="upper right")
label(a1, "(a)"); label(a2, "(b)"); save(fig, "fig4_11_bratu")

# 12 Lotka-Volterra
D = load("lotka_volterra_data")
fig, (a1, a2) = plt.subplots(1, 2, figsize=W2)
a1.plot(D["t"], D["Zr"][:, 0], color="0.72", lw=2.2, label="RK4")
a1.plot(D["t"], D["Zr"][:, 1], color="0.72", lw=2.2)
a1.plot(D["t"], D["Z"][:, 0], "-", label="$x$, causal PINN"); a1.plot(D["t"], D["Z"][:, 1], "--", label="$y$, causal PINN")
a1.plot(D["t"], D["Zp"][:, 0], ":", label="$x$, plain PINN")
a1.set_xlabel("$t$"); a1.set_ylim(-0.3, 6.2); a1.legend(loc="upper left", fontsize=7, ncol=2)
a2.plot(D["Zr"][:, 0], D["Zr"][:, 1], color="0.72", lw=2.2); a2.plot(D["Z"][:, 0], D["Z"][:, 1], "-")
a2.plot([1], [1], "ko", ms=3); a2.set_xlabel("$x$ (prey)"); a2.set_ylabel("$y$ (predator)")
label(a1, "(a)"); label(a2, "(b)"); save(fig, "fig4_12_lotka_volterra")

# 13 LV inverse
D = load("lv_inverse_data")
fig, ax = plt.subplots(figsize=W1)
ax.plot(D["t"], D["Z"][:, 0], "-", label="$x$, PINN"); ax.plot(D["t"], D["Z"][:, 1], "--", label="$y$, PINN")
ax.plot(D["td"], D["Zd"][:, 0], "o", ms=3, mfc="none", label="data $x$")
ax.plot(D["td"], D["Zd"][:, 1], "s", ms=3, mfc="none", label="data $y$")
ax.set_xlabel("$t$"); ax.set_ylim(0, 7.2); ax.legend(ncol=4, loc="upper left", fontsize=7); save(fig, "fig4_13_lv_inverse")

# 20 coupled masses
D = load("masses_data")
fig, (a1, a2) = plt.subplots(1, 2, figsize=W2)
for i in range(2):
    a1.plot(D["t"], D["ex"][:, i], color="0.72", lw=2.2, label="exact" if i == 0 else None)
    a1.plot(D["t"], D["x"][:, i], LS[i], label=f"$x_{i + 1}$, PINN")
a1.set_xlabel("$t$"); a1.set_ylim(-1.15, 1.6); a1.legend(loc="upper right", ncol=3, fontsize=7)
for i in range(2):
    a2.semilogy(D["t"], np.abs(D["x"][:, i] - D["ex"][:, i]) + 1e-16, LS[i], label=f"error in $x_{i + 1}$")
a2.semilogy(D["t"], np.abs(D["E"] - 1) + 1e-16, LS[2], label="energy deviation")
a2.set_xlabel("$t$"); a2.set_ylim(1e-8, 1); a2.legend(loc="upper right", ncol=3, fontsize=6.5, handlelength=1.6, columnspacing=0.8)
label(a1, "(a)"); label(a2, "(b)"); save(fig, "fig4_20_masses")

# 14 stability functions on the negative real axis
z = np.linspace(-4, 0.5, 900)
R = {"explicit Euler": 1 + z, "RK4": 1 + z + z**2/2 + z**3/6 + z**4/24, "implicit Euler": 1/(1 - z)}
fig, ax = plt.subplots(figsize=W1)
for i, (k, v) in enumerate(R.items()): ax.plot(z, np.abs(v), LS[i], label=k)
ax.axhline(1, lw=0.5, color="k"); ax.set_ylim(0, 3); ax.set_xlabel(r"$z=h\lambda$"); ax.set_ylabel(r"$|R(z)|$")
ax.legend(loc="upper center"); save(fig, "fig4_14_stability")

# 15 stiff linear PINN
D = load("stiff_linear_data"); t = D["t"]
ex = np.stack([np.exp(-t) + np.exp(-1000*t), np.exp(-t) - np.exp(-1000*t)], 1)
fig, (a1, a2) = plt.subplots(1, 2, figsize=W2)
for ax, key, ttl in ((a1, "t_uniform", "(a) $u_0+tN$, uniform"), (a2, "phi_uniform", r"(b) $u_0+(1-e^{-1000t})N$")):
    ax.semilogx(t[1:], ex[1:, 0], color="0.72", lw=2.2); ax.semilogx(t[1:], ex[1:, 1], color="0.72", lw=2.2)
    ax.semilogx(t[1:], D[key][1:, 0], "-", label="$u_1$"); ax.semilogx(t[1:], D[key][1:, 1], "--", label="$u_2$")
    ax.set_xlabel("$t$"); ax.set_ylim(-1.2, 2.6); ax.legend(loc="lower left"); label(ax, ttl)
save(fig, "fig4_15_stiff_pinn")

# 16 van der Pol
D = load("vanderpol_data")
fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(6.2, 2.3))
for ax, mu, L, ttl in ((a1, 1, 1, r"(a) $\mu=1$"), (a2, 10, 1, r"(b) $\mu=10$, $L=1$"),
                       (a3, 10, 0.5, r"(c) $\mu=10$, $L=0.5$")):
    ax.plot(D[f"t{mu}_{L}"], D[f"r{mu}_{L}"], color="0.72", lw=2.2, label="Radau")
    ax.plot(D[f"t{mu}_{L}"], D[f"x{mu}_{L}"], "-", label="marching PINN")
    ax.set_xlabel("$t$"); ax.set_ylim(-3, 4.6); label(ax, ttl)
a1.set_ylabel("$x$"); a1.legend(loc="lower left", fontsize=7)
save(fig, "fig4_16_vanderpol")

# 17 convergence
T = txt("convergence")
rows = re.findall(r"^\s+(\d+)\s+([\d.e+-]+)\s+(?:[\d.]+\s+)?([\d.e+-]+)", T.split("shooting")[0], re.M)
n = np.array([int(r[0]) for r in rows]); ee = np.array([float(r[1]) for r in rows]); er = np.array([float(r[2]) for r in rows])
sh = re.findall(r"^\s+(\d+)\s+([\d.e+-]+)", T.split("shooting")[1].split("PINN")[0], re.M)
pw = re.findall(r"^\s+(\d+)\s+(\d+)\s+[\d.e+-]+\s+([\d.e+-]+)", T.split("width")[1], re.M)
fig, (a1, a2) = plt.subplots(1, 2, figsize=W2)
a1.loglog(n, ee, "o-", ms=3, mfc="none", label="Euler"); a1.loglog(n, er, "s--", ms=3, mfc="none", label="RK4")
a1.loglog([int(s[0]) for s in sh], [float(s[1]) for s in sh], "^:", ms=3, mfc="none", label="shooting (BVP)")
a1.set_xlabel("number of steps $n$"); a1.set_ylabel("error"); a1.legend(loc="lower left")
a2.loglog([int(p[1]) for p in pw], [float(p[2]) for p in pw], "o-", ms=3, mfc="none")
a2.set_xlabel("PINN parameters"); a2.set_ylabel("max error"); a2.set_ylim(1e-6, 1e-3)
label(a1, "(a)"); label(a2, "(b)"); save(fig, "fig4_17_convergence")

# 18 accuracy against cost
rows = re.findall(r"^(\S+(?: \S+)?)\s{2,}(.+?)\s{2,}([\d.e+-]+)\s+(\d+)\s+\S+$", txt("compare_methods"), re.M)
fig, ax = plt.subplots(figsize=W1)
marks = {"decay": "o", "BVP": "s", "Lotka-Volterra": "^", "Prothero-Robinson": "D"}
for p, m, e, c in rows:
    ax.loglog(int(c), float(e), marks[p], ms=4, mfc="k" if "PINN" in m else "none",
              label=p if "PINN" in m else None)
ax.set_xlabel("evaluations"); ax.set_ylabel("max error")
ax.text(0.97, 0.05, "filled: PINN, open: classical", transform=ax.transAxes, ha="right", fontsize=7.5)
ax.set_ylim(1e-11, 1e0); ax.legend(loc="upper left", fontsize=7, ncol=2); save(fig, "fig4_18_cost")

# 19 parametric PINN
rows = re.findall(r"^\s+([\d.]+)\s+([\d.]+e[+-]\d+)$", txt("parametric_decay"), re.M)
k = np.array([float(r[0]) for r in rows]); e = np.array([float(r[1]) for r in rows])
fig, ax = plt.subplots(figsize=W1)
ax.semilogy(k, e, "o-", ms=3, mfc="none"); ax.axvspan(0.5, 5, color="0.9", lw=0)
ax.text(2.75, 2e-2, "training range", ha="center", fontsize=8)
ax.set_xlabel("$k$"); ax.set_ylabel("max error"); save(fig, "fig4_19_parametric")
print("figures written to", OUT)
