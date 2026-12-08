"""Generate all black-and-white figures for Chapter 3 (PDF and EPS).
Curves labelled as training results come from real runs of the programs
in this folder (same seeds, so they match the printed outputs).
Run:  python3 make_figures.py   (after the programs, which write .npz data)"""
import os, math, pathlib
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import torch
from scipy.stats import qmc

HERE = pathlib.Path(__file__).resolve().parent
RES = HERE.parents[1]/"numerical_results"/"chapter03"
OUT = HERE.parents[1]/"figures"/"chapter03"
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times", "Nimbus Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 9, "axes.labelsize": 9,
    "legend.fontsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "lines.linewidth": 1.0, "axes.linewidth": 0.6, "legend.frameon": False,
    "axes.prop_cycle": matplotlib.cycler(color=["k"])})
W1, W2 = (4.0, 2.55), (6.2, 2.5)
LS = ["-", "--", ":", "-."]

def save(fig, name):
    fig.tight_layout()
    for ext in ("pdf", "eps"):
        fig.savefig(OUT/f"{name}.{ext}")
    plt.close(fig)

def arrow(ax, p, q):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=8,
                                 lw=0.7, color="k", shrinkA=0, shrinkB=0))

def box(ax, x, y, w, h, text, fs=8.5):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.04",
                                fc="white", ec="k", lw=0.8))
    ax.text(x + w/2, y + h/2, text, ha="center", va="center", fontsize=fs)

# ---------------------------------------------------------------- schematic
fig, ax = plt.subplots(figsize=(6.0, 2.9)); ax.set_axis_off()
ax.set_xlim(0, 12); ax.set_ylim(0, 5.6)
box(ax, 0.1, 2.3, 1.5, 1.0, "input\n$(x,t)$")
box(ax, 2.2, 2.0, 2.2, 1.6, "network\n$N_{\\theta}$\n(tanh MLP)")
box(ax, 5.0, 2.3, 1.7, 1.0, "trial\n$u_{\\theta}=g+\\varphi N_{\\theta}$", fs=8)
box(ax, 7.3, 3.9, 2.4, 1.2, "autodiff:\n$\\partial_t u_{\\theta},\\ \\partial_{xx}u_{\\theta}$")
box(ax, 7.3, 0.3, 2.4, 1.2, "constraints\n$u_{\\theta}(x,0)-u_0$, $\\mathcal{B}[u_{\\theta}]$", fs=8)
box(ax, 7.3, 2.15, 2.4, 1.3, "residual\n$r_{\\theta}=\\mathcal{D}[u_{\\theta}]-f$")
box(ax, 10.3, 2.15, 1.6, 1.3, "loss\n$\\mathcal{L}(\\theta)$")
arrow(ax, (1.6, 2.8), (2.2, 2.8)); arrow(ax, (4.4, 2.8), (5.0, 2.8))
arrow(ax, (6.7, 3.0), (7.3, 4.4)); arrow(ax, (6.7, 2.6), (7.3, 0.9))
arrow(ax, (8.5, 3.9), (8.5, 3.45)); arrow(ax, (9.7, 2.8), (10.3, 2.8))
arrow(ax, (9.7, 0.9), (11.1, 2.15))
ax.annotate("", xy=(3.3, 3.6), xytext=(11.1, 3.45),
            arrowprops=dict(arrowstyle="-|>", lw=0.7, color="k", ls="--",
                            connectionstyle="arc3,rad=0.42", mutation_scale=8))
ax.text(7.0, 5.35, "optimiser: $\\theta\\leftarrow\\theta-\\eta\\,\\nabla_{\\theta}\\mathcal{L}$",
        ha="center", fontsize=8.5)
save(fig, "fig3_01_schematic")


# -------------------------------------------- polynomial least squares
tcol = np.linspace(0, 1, 21); tt = np.linspace(0, 1, 1001); errs = []
for n in range(1, 9):
    j = np.arange(1, n + 1)
    A = j*tcol[:, None]**(j - 1) + tcol[:, None]**j
    a, *_ = np.linalg.lstsq(A, -np.ones_like(tcol), rcond=None)
    errs.append(np.abs(1 + (tt[:, None]**j) @ a - np.exp(-tt)).max())
fig, ax = plt.subplots(figsize=W1)
ax.semilogy(range(1, 9), errs, "ko-", ms=4, mfc="white")
ax.set_xlabel("polynomial degree $n$"); ax.set_ylabel("maximum error")
save(fig, "fig3_02_poly_collocation")

# ------------------------------------------------------- first PINN (ODE)
import pinn_ode
net, hist = pinn_ode.train()
hist = np.array(hist)
t = torch.linspace(0, 2, 401).reshape(-1, 1)
with torch.no_grad(): ut = net(t).numpy().ravel()
ts = t.numpy().ravel()
fig, axs = plt.subplots(1, 2, figsize=W2)
axs[0].plot(ts, np.exp(-ts), "-", lw=2.2, color="0.75", label="exact $e^{-t}$")
axs[0].plot(ts, ut, "k--", label="PINN $u_\\theta$")
tc = np.linspace(0, 2, 32); axs[0].plot(tc, np.zeros_like(tc), "k|", ms=5,
                                        label="collocation points")
axs[0].set_xlabel("$t$"); axs[0].legend()
it = np.arange(1, len(hist) + 1)
axs[1].loglog(it, hist[:, 0], "k-", label="$\\mathcal{L}_r$")
axs[1].loglog(it, hist[:, 1], "k:", label="$\\mathcal{L}_{ic}$")
axs[1].set_xlabel("iteration"); axs[1].legend()
save(fig, "fig3_03_ode_pinn")

# ---------------------------------------------------------- inverse problem
import inverse_decay as inv
net, ks = inv.train()
fig, axs = plt.subplots(1, 2, figsize=W2)
axs[0].plot(np.arange(1, len(ks) + 1), ks, "k-"); axs[0].axhline(2, color="k", ls=":")
axs[0].set_xlabel("iteration"); axs[0].set_ylabel("$k$")
with torch.no_grad(): ut = net(t).numpy().ravel()
axs[1].plot(ts, np.exp(-2*ts), color="0.7", lw=2.2, label="$e^{-2t}$")
axs[1].plot(ts, ut, "k--", label="PINN")
axs[1].plot(inv.t_d.numpy(), inv.u_d.numpy(), "ko", ms=3.5, mfc="white", label="data")
axs[1].set_xlabel("$t$"); axs[1].legend()
save(fig, "fig3_04_inverse")

# --------------------------------------------------------------- point sets
from sampling import point_set, g2, I
fig, axs = plt.subplots(1, 4, figsize=(6.2, 1.9))
for ax, kind in zip(axs, ["grid", "random", "LHS", "Sobol"]):
    P = point_set(kind, 16, 0)
    ax.plot(P[:, 0], P[:, 1], "ko", ms=3)
    if kind == "LHS":
        for v in np.arange(1, 16)/16:
            ax.axvline(v, color="0.8", lw=0.4); ax.axhline(v, color="0.8", lw=0.4)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_aspect("equal")
    ax.set_xticks([0, 1]); ax.set_yticks([0, 1]); ax.set_title(kind, fontsize=9)
save(fig, "fig3_05_point_sets")

Ns = [16, 64, 256, 1024]
fig, ax = plt.subplots(figsize=W1)
for j, kind in enumerate(["grid", "random", "LHS", "Sobol"]):
    rms = [np.sqrt(np.mean([(g2(point_set(kind, n, s)).mean() - I)**2
                            for s in range(50)])) for n in Ns]
    ax.loglog(Ns, rms, "k" + ["s", "o", "^", "d"][j], ls=LS[j], ms=4,
              mfc="white", label=kind)
ax.loglog(Ns, 0.5*np.array(Ns, float)**-0.5, color="0.6", lw=0.8)
ax.text(300, 0.045, "$N^{-1/2}$", fontsize=8)
ax.set_xlabel("number of points $N$"); ax.set_ylabel("rms error"); ax.legend()
save(fig, "fig3_06_integration_error")

# ---------------------------------------------------------- adaptive (RAD)
import adaptive_sampling as ad
xt = torch.linspace(0, 1, 801).reshape(-1, 1)
e_u, xu, uu = ad.run(24, False); e_a, xa, ua = ad.run(24, True)
fig, axs = plt.subplots(1, 2, figsize=W2)
with torch.no_grad():
    axs[0].plot(xt.ravel(), ad.u_ex(xt).ravel(), color="0.7", lw=2.2, label="exact")
    axs[0].plot(xt.ravel(), uu(xt).ravel(), "k--", label="uniform")
    axs[0].plot(xt.ravel(), ua(xt).ravel(), "k:", label="RAD")
axs[0].set_xlabel("$x$"); axs[0].legend(loc="upper left")
axs[1].plot(xu.ravel(), np.full(24, 1.0), "k|", ms=8)
axs[1].plot(xa.ravel().numpy(), np.full(24, 0.0), "k|", ms=8)
axs[1].set_yticks([0, 1]); axs[1].set_yticklabels(["RAD", "uniform"])
axs[1].set_ylim(-0.6, 1.6); axs[1].set_xlim(0, 1); axs[1].set_xlabel("$x$")
save(fig, "fig3_07_adaptive")

# --------------------------------------------------------- distance functions
g = np.linspace(-1.2, 1.2, 241); X, Y = np.meshgrid(g, g)
fig, axs = plt.subplots(1, 2, figsize=(5.6, 2.6))
phi_r = (1 - X**2)*(1 - Y**2); phi_r[(abs(X) > 1) | (abs(Y) > 1)] = np.nan
phi_d = 1 - X**2 - Y**2; phi_d[phi_d < 0] = np.nan
for ax, P, ttl in zip(axs, [phi_r, phi_d], ["$(1-x^2)(1-y^2)$", "$1-x^2-y^2$"]):
    cs = ax.contour(X, Y, P, levels=[0.1, 0.3, 0.5, 0.7, 0.9], colors="k",
                    linewidths=0.6)
    ax.clabel(cs, fontsize=7, fmt="%.1f")
    ax.set_aspect("equal"); ax.set_title(ttl, fontsize=9)
axs[0].plot([-1, 1, 1, -1, -1], [-1, -1, 1, 1, -1], "k", lw=1.2)
th = np.linspace(0, 2*np.pi, 200); axs[1].plot(np.cos(th), np.sin(th), "k", lw=1.2)
save(fig, "fig3_08_distance")

# ------------------------------------------------------------- soft vs hard
from poisson1d import train_poisson, errors, test_residual, Sine
s = 1 + np.array([0.0, 0.5, 1.0])
lams = np.logspace(-2, 4, 61)
uend, viol = [], []
for lam in lams:
    M = np.array([[2 + 2*lam, 2/3*s.sum()], [2/3*s.sum(), 2/3*(s**2).sum()]])
    aa, bb = np.linalg.solve(M, [2*lam, 0]); viol.append(abs(aa - 1)); uend.append(aa + bb)
fig, axs = plt.subplots(1, 2, figsize=W2)
axs[0].semilogx(lams, uend, "k-", label="soft: $u(1)$")
axs[0].axhline(0.379310, color="k", ls="--", label="hard: $u(1)$")
axs[0].axhline(np.exp(-1), color="k", ls=":", label="exact $e^{-1}$")
axs[0].set_xlabel("$\\lambda$"); axs[0].legend(loc="lower right")
x = torch.linspace(0, 1, 401).reshape(-1, 1)
for j, (hard, lam, lab) in enumerate([(True, 0, "hard"), (False, 1.0, "soft, $\\lambda=1$"),
                                      (False, 1e4, "soft, $\\lambda=10^4$")]):
    u, _ = train_poisson(hard=hard, lam_b=lam)
    with torch.no_grad(): e = (u(x) - torch.sin(math.pi*x)).numpy().ravel()
    axs[1].plot(x.ravel(), e, "k", ls=LS[j], label=lab)
axs[1].set_xlabel("$x$"); axs[1].set_ylabel("$u_\\theta-u$"); axs[1].legend(fontsize=7)
axs[1].ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
save(fig, "fig3_09_soft_hard")

# ------------------------------------------------------------ hyperparameters
fig, ax = plt.subplots(figsize=W1)
for j, (lab, act) in enumerate([("tanh", torch.nn.Tanh), ("sin", Sine),
                                ("SiLU", torch.nn.SiLU), ("ReLU", torch.nn.ReLU)]):
    _, h = train_poisson(act=act); ax.semilogy(h, "k", ls=LS[j], label=lab)
ax.set_xlabel("iteration"); ax.set_ylabel("loss")
ax.legend(ncol=4, loc="lower center", bbox_to_anchor=(0.5, 1.0))
save(fig, "fig3_10_activation")

fig, ax = plt.subplots(figsize=W1)
for j, lr in enumerate([1e-4, 1e-3, 1e-2, 5e-2]):
    _, h = train_poisson(lr=lr)
    ax.semilogy(h, "k", ls=LS[j], label=["$10^{-4}$", "$10^{-3}$", "$10^{-2}$",
                                         "$5\\times10^{-2}$"][j])
ax.set_xlabel("iteration"); ax.set_ylabel("loss")
ax.legend(ncol=4, loc="lower center", bbox_to_anchor=(0.5, 1.0), title=None)
save(fig, "fig3_11_learning_rate")

fig, axs = plt.subplots(1, 2, figsize=W2)
xg = torch.linspace(0, 1, 501).reshape(-1, 1)
for j, n in enumerate([4, 16]):
    u, _ = train_poisson(n_col=n)
    xr = xg.clone().requires_grad_(True)
    du = torch.autograd.grad(u(xr).sum(), xr, create_graph=True)[0]
    d2 = torch.autograd.grad(du.sum(), xr)[0]
    r = (-d2 - math.pi**2*torch.sin(math.pi*xr)).detach().numpy().ravel()
    with torch.no_grad(): e = (u(xg) - torch.sin(math.pi*xg)).numpy().ravel()
    axs[0].plot(xg.ravel(), r, "k", ls=LS[j], label=f"$N={n}$")
    axs[1].plot(xg.ravel(), e, "k", ls=LS[j], label=f"$N={n}$")
    xc = np.arange(1, n + 1)/(n + 1)
    if n == 4: axs[0].plot(xc, 0*xc, "ko", ms=3.5, mfc="white")
axs[0].set_xlabel("$x$"); axs[0].set_ylabel("residual $r_\\theta$"); axs[0].legend()
axs[1].set_xlabel("$x$"); axs[1].set_ylabel("$u_\\theta-u$"); axs[1].legend()
save(fig, "fig3_12_collocation")

fig, axs = plt.subplots(1, 3, figsize=(6.2, 2.1))
for ax, k in zip(axs, [1, 2, 4]):
    u, _ = train_poisson(k=k, n_col=128)
    with torch.no_grad():
        ax.plot(xg.ravel(), torch.sin(k*math.pi*xg).ravel(), color="0.7", lw=2.2)
        ax.plot(xg.ravel(), u(xg).ravel(), "k--")
    ax.set_title(f"$k={k}$", fontsize=9); ax.set_xlabel("$x$")
save(fig, "fig3_13_spectral")

# --------------------------------------------------------------- error bounds
net, _ = pinn_ode.train()
t = torch.linspace(0, 2, 4001).reshape(-1, 1).requires_grad_(True)
ut = net(t); dut = torch.autograd.grad(ut.sum(), t)[0]
r = (dut + ut).detach().numpy().ravel(); e = (ut - torch.exp(-t)).detach().numpy().ravel()
ts = t.detach().numpy().ravel(); gg = np.exp(ts)*np.abs(r)
Ic = np.concatenate([[0], np.cumsum((gg[1:] + gg[:-1])/2*np.diff(ts))])
bound = np.exp(-ts)*(abs(e[0]) + Ic)
fig, axs = plt.subplots(1, 2, figsize=W2)
axs[0].plot(ts, np.abs(e), "k-", label="$|e(t)|$")
axs[0].plot(ts, bound, "k--", label="bound")
axs[0].set_xlabel("$t$"); axs[0].legend()
axs[0].ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
Nn = [4, 8, 16, 64]; ee, bb = [], []
x = torch.linspace(0, 1, 4001).reshape(-1, 1).requires_grad_(True)
for n in Nn:
    u, _ = train_poisson(n_col=n); ux = u(x)
    du = torch.autograd.grad(ux.sum(), x, create_graph=True)[0]
    d2 = torch.autograd.grad(du.sum(), x)[0]
    rr = (-d2 - math.pi**2*torch.sin(math.pi*x)).detach().numpy().ravel()
    ee.append(np.abs((ux - torch.sin(math.pi*x)).detach().numpy()).max())
    bb.append(np.abs(rr).max()/8)
axs[1].loglog(Nn, ee, "ko-", ms=4, mfc="white", label="$\\max|e|$")
axs[1].loglog(Nn, bb, "ks--", ms=4, mfc="white", label="$\\max|r|/8$")
axs[1].set_xticks(Nn); axs[1].set_xticklabels([str(n) for n in Nn])
axs[1].minorticks_off()
axs[1].set_xlabel("collocation points $N$"); axs[1].legend()
save(fig, "fig3_14_error_bounds")

# -------------------------------------------------- reference implementation
d = np.load(RES/"pinn_poisson_data.npz")
fig, axs = plt.subplots(1, 2, figsize=W2)
h = d["history"]; axs[0].semilogy(np.arange(1, len(h) + 1), h, "k-")
axs[0].axvline(2000, color="k", ls=":"); axs[0].text(2050, h.max()/5, "L-BFGS", fontsize=8)
axs[0].text(300, h.max()/5, "Adam", fontsize=8)
axs[0].set_xlabel("iteration / evaluation"); axs[0].set_ylabel("loss")
axs[1].plot(d["x"], d["res"]*1e3, "k-", label="residual $\\times10^{3}$")
axs[1].plot(d["x"], d["err"]*1e6, "k--", label="error $\\times10^{6}$")
axs[1].set_xlabel("$x$"); axs[1].legend(fontsize=7)
save(fig, "fig3_15_poisson_reference")


d = np.load(RES/"poisson2d_data.npz")
fig, axs = plt.subplots(1, 2, figsize=W2)
h = d["hist"]; axs[0].semilogy(np.arange(1, len(h) + 1), h, "k-")
axs[0].axvline(2000, color="k", ls=":")
axs[0].set_xlabel("iteration / evaluation"); axs[0].set_ylabel("loss")
gg = np.linspace(0, 1, 101); Xg, Yg = np.meshgrid(gg, gg, indexing="ij")
cs = axs[1].contour(Xg, Yg, d["E"]*1e5, levels=6, colors="k", linewidths=0.6)
axs[1].clabel(cs, fontsize=7, fmt="%.1f"); axs[1].set_aspect("equal")
axs[1].set_xlabel("$x$"); axs[1].set_ylabel("$y$")
axs[1].set_title("$10^{5}(u_\\theta-u)$", fontsize=9)
save(fig, "fig3_16_poisson2d")

d = np.load(RES/"burgers_data.npz")
fig, axs = plt.subplots(1, 2, figsize=W2)
for ax, nu in zip(axs, [0.2, 0.05]):
    ax.plot(d["x"], -np.tanh(d["x"]/(2*nu)), color="0.7", lw=2.2, label="exact")
    ax.plot(d["x"], d[f"u_{nu}"], "k--", label="PINN")
    ax.set_title(f"$\\nu={nu}$", fontsize=9); ax.set_xlabel("$x$")
axs[1].set_xlim(-0.3, 0.3); axs[0].legend()
save(fig, "fig3_17_burgers")

d = np.load(RES/"heat_data.npz")
fig, axs = plt.subplots(1, 2, figsize=W2)
h = d["hist"]
for j, lab in enumerate(["$\\mathcal{L}_r$", "$\\mathcal{L}_{ic}$", "$\\mathcal{L}_{bc}$"]):
    axs[0].semilogy(np.arange(1, len(h) + 1), h[:, j], "k", ls=LS[j], label=lab)
axs[0].axvline(5000, color="0.5", lw=0.5)
axs[0].set_xlabel("iteration / evaluation"); axs[0].legend()
Xg, Tg = np.meshgrid(np.linspace(0, 1, 101), np.linspace(0, 0.5, 101), indexing="ij")
cs = axs[1].contour(Xg, Tg, np.abs(d["E"])*1e4, levels=[0.5, 1, 2, 3], colors="k",
                    linewidths=0.6)
axs[1].clabel(cs, fontsize=7, fmt="%g")
axs[1].set_xlabel("$x$"); axs[1].set_ylabel("$t$")
axs[1].set_title("$10^{4}\\,|u_\\theta-u|$", fontsize=9)
save(fig, "fig3_18_heat")
print("figures written to", OUT)
