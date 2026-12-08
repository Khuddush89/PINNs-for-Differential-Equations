"""Generate all black-and-white figures for Chapter 7 (PDF and EPS) from
the data written by the programs in this folder (numerical_results/chapter07).
Run:  python3 make_figures.py   (after the programs)"""
import os, pathlib
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = pathlib.Path(__file__).resolve().parent
RES = HERE.parents[1]/"numerical_results"/"chapter07"
OUT = HERE.parents[1]/"figures"/"chapter07"
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times", "Nimbus Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 9, "axes.labelsize": 9,
    "legend.fontsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "lines.linewidth": 1.0, "axes.linewidth": 0.6, "legend.frameon": False,
    "axes.prop_cycle": matplotlib.cycler(color=["k"]), "image.cmap": "gray"})
W1, W2 = (4.0, 2.55), (6.2, 2.5)
load = lambda name: np.load(RES/f"{name}.npz")

def save(fig, name):
    fig.tight_layout()
    for ext in ("pdf", "eps"):
        fig.savefig(OUT/f"{name}.{ext}")
    plt.close(fig)

def titles(*axes):
    for a, s in zip(axes, "abcdef"): a.set_title(f"({s})", fontsize=9)

# 01 inverse oscillator
z = load("inv_ode"); fig, (a1, a2) = plt.subplots(1, 2, figsize=W2)
a1.plot(z["tt"], z["ye"], "-", label="exact"); a1.plot(z["tt"], z["up5"], "--", label="PINN")
a1.plot(z["td"], z["yd5"], "o", ms=2.5, mfc="none", label="data (5%)")
a1.set_xlabel("$t$"); a1.set_ylabel("$y$"); a1.legend(loc="upper right")
m = z["tt"] >= 4.5
for k, ls, lab in (("ye", "-", "exact"), ("up0", "--", "PINN, 0%"), ("up1", "-.", "PINN, 1%"), ("up5", ":", "PINN, 5%")):
    a2.plot(z["tt"][m], z[k][m], ls, label=lab)
a2.set_xlabel("$t$"); a2.legend(fontsize=7); titles(a1, a2); save(fig, "fig7_01_inv_ode")

# 02 identifiability
z = load("inv_identifiability"); fig, ax = plt.subplots(figsize=W1)
cs = ax.contour(z["P"], z["Q"], np.log10(z["S"]), levels=12, colors="k", linewidths=0.6)
ax.clabel(cs, fontsize=6, fmt="%.1f")
ax.plot([2.5], [1.5], "ko", ms=4); ax.plot([z["ls"][0]], [z["ls"][1]], "o", mfc="w", mec="k", ms=5)
ax.set_xlabel("$p$"); ax.set_ylabel("$q$"); save(fig, "fig7_02_identifiability")

# 03 coefficient recovery
z = load("inv_coeff"); fig, axs = plt.subplots(1, 2, figsize=W2)
for a, key in zip(axs, ("0_001", "0_01")):
    a.plot(z["xt"], z["ke"], "-"); a.plot(z["xt"], z["kp" + key], "--"); a.plot(z["xt"], z["kl" + key], ":")
    a.set_xlabel("$x$"); a.set_ylabel("$k(x)$")
titles(*axs); save(fig, "fig7_03_inv_coeff")

# 04 adaptive sampling
z = load("adaptive_sampling"); fig, (a1, a2) = plt.subplots(1, 2, figsize=W2)
for k, ls in (("uniform", "-"), ("random", ":"), ("RAR", "--")):
    a1.semilogy(z["xt"], z["E_" + k] + 1e-12, ls, label=k)
a1.set_xlabel("$x$"); a1.set_ylabel("error"); a1.legend(fontsize=7)
for i, k in enumerate(("uniform", "random", "RAR", "RAD")):
    a2.plot(z["X_" + k], np.full(z["X_" + k].size, i), "|", ms=8)
a2.set_yticks(range(4)); a2.set_yticklabels(["uniform", "random", "RAR", "RAD"]); a2.set_ylim(-0.6, 3.6)
a2.axvline(0.6, ls=":", lw=0.6); a2.set_xlabel("$x$"); titles(a1, a2); save(fig, "fig7_04_adaptive")

# 05 loss balancing
z = load("loss_balance"); fig, (a1, a2) = plt.subplots(1, 2, figsize=W2)
a1.semilogy(10*np.arange(1, z["lam_hist"].size + 1), z["lam_hist"], "-")
a1.set_xlabel("Adam step"); a1.set_ylabel(r"$\lambda$")
a2.semilogy(z["xt"], z["fixed100"] + 1e-12, "-", label=r"$\lambda=100$")
a2.semilogy(z["xt"], z["anneal1"] + 1e-12, "--", label="annealing")
if "hardsin0" in z.files: a2.semilogy(z["xt"], z["hardsin0"] + 1e-12, ":", label=r"hard, $\sin\pi x$")
a2.set_xlabel("$x$"); a2.set_ylabel("error"); a2.legend(fontsize=7); titles(a1, a2); save(fig, "fig7_05_loss_balance")

# 06 domain decomposition
z = load("domain_decomp"); x = z["xt"]; fig, (a1, a2) = plt.subplots(1, 2, figsize=W2)
a1.plot(x, z["ue"], "-", label="exact"); a1.plot(x, z["XPINN"], "--", label="XPINN")
for e in (0.25, 0.5, 0.75):
    a1.axvline(e, ls=":", lw=0.6); a2.axvline(e, ls=":", lw=0.4)
a1.set_xlabel("$x$"); a1.legend(fontsize=7)
a2.semilogy(x, np.abs(z["single_PINN"] - z["ue"]) + 1e-12, "-", label="single")
a2.semilogy(x, np.abs(z["cPINN"] - z["ue"]) + 1e-12, "--", label="cPINN")
a2.semilogy(x, np.abs(z["XPINN_p_flux"] - z["ue"]) + 1e-12, ":", label="XPINN+flux")
a2.set_xlabel("$x$"); a2.set_ylabel("error"); a2.set_ylim(1e-8, 1); a2.legend(fontsize=7, loc="lower right")
titles(a1, a2); save(fig, "fig7_06_domain_decomp")

# 07 domain decomposition in 2-D: error maps
z = load("domain_decomp_2d"); fig, axs = plt.subplots(1, 2, figsize=W2)
for a, k in zip(axs, ("single_PINN", "cPINN")):
    cs = a.contour(z["x"], z["x"], np.log10(z[k] + 1e-12), levels=[-4, -3, -2, -1], colors="k", linewidths=0.6)
    a.clabel(cs, fontsize=6, fmt="%d"); a.axvline(0.5, ls=":", lw=0.6); a.set_aspect("equal")
    a.set_xlabel("$x$"); a.set_ylabel("$y$")
titles(*axs); save(fig, "fig7_07_domain_decomp_2d")

# 08 VPINN, rough case
z = load("vpinn"); fig, ax = plt.subplots(figsize=W1); ub = np.abs(z["xt"])**1.5 - 1
for k, ls, lab in (("bPINN", "-", "PINN"), ("bVPINN", "--", "VPINN"), ("bgal", ":", "Galerkin")):
    ax.semilogy(z["xt"], np.abs(z[k] - ub) + 1e-12, ls, label=lab)
ax.set_xlabel("$x$"); ax.set_ylabel("error"); ax.set_ylim(1e-6, 1); ax.legend(fontsize=7); save(fig, "fig7_08_vpinn")

# 08 grey-box model
z = load("hybrid_ude"); y = z["y"]; fig, (a1, a2) = plt.subplots(1, 2, figsize=W2)
a1.axvspan(0, 2.6, color="0.9"); a1.plot(y, z["g"], "-", label="$g$"); a1.plot(y, z["G"], "--", label="grey")
a1.plot(y, z["H"] + 0.5*y, ":", label="black $+0.5y$"); a1.set_xlabel("$y$"); a1.legend(fontsize=7)
t = np.linspace(0, 10, z["exact"].shape[0])
for j in range(2):
    a2.plot(t, z["exact"][:, j], "-"); a2.plot(t, z["grey"][:, j], "--"); a2.plot(t, z["black"][:, j], ":")
a2.set_xlabel("$t$"); a2.set_ylabel("$y$"); titles(a1, a2); save(fig, "fig7_09_hybrid_ude")

# 09 DeepONet
z = load("deeponet"); x = z["x"]; fig, axs = plt.subplots(1, 2, figsize=W2)
for a, k in zip(axs, ("20", "5")):
    a.plot(x, z["F" + k][0], ":", lw=0.7); a.plot(x, z["G" + k][0], "-"); a.plot(x, z["P" + k][0], "--")
    a.set_xlabel("$x$")
titles(*axs); save(fig, "fig7_10_deeponet")

# 10 FNO
z = load("fno"); x = z["x"]; fig, axs = plt.subplots(1, 2, figsize=W2)
for a, (u0, uT, p) in zip(axs, ((z["u0"][0], z["uT"][0], z["pred"][0]), (z["v0"][0], z["vT"][0], z["vp"][0]))):
    a.plot(x, u0, ":"); a.plot(x, uT, "-"); a.plot(x, p, "--"); a.set_xlabel("$x$")
titles(*axs); save(fig, "fig7_11_fno")

# 11 SIR
z = load("case_sir"); fig, ax = plt.subplots(figsize=W1)
ax.plot(z["td"], z["Id"], "o", ms=3, mfc="none"); ax.plot(z["tt"], z["Ie"], "-"); ax.plot(z["tt"], z["Ip"], "--")
ax.set_xlabel("$t$ (days)"); ax.set_ylabel("$I$"); save(fig, "fig7_12_sir")
print("figures written to", OUT)
