"""Generate all black-and-white figures for Chapter 2 (PDF and EPS).
Curves labelled as training results come from real runs of the
programs in this folder.  Run:  python3 make_figures.py"""
import os, math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch

OUT = os.path.join("..", "..", "figures", "chapter02")
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times", "Nimbus Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 9, "axes.labelsize": 9,
    "legend.fontsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "lines.linewidth": 1.0, "axes.linewidth": 0.6, "legend.frameon": False,
    "axes.prop_cycle": matplotlib.cycler(color=["k"])})
W1, W2 = (4.0, 2.55), (6.2, 2.5)

def save(fig, name):
    fig.tight_layout()
    for ext in ("pdf", "eps"):
        fig.savefig(os.path.join(OUT, f"{name}.{ext}"))
    plt.close(fig)

def arrow(ax, p, q, **kw):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=8,
                                 lw=0.7, color="k", shrinkA=0, shrinkB=0, **kw))

def node(ax, xy, r, text="", fc="white", fs=9):
    ax.add_patch(Circle(xy, r, fc=fc, ec="k", lw=0.8, zorder=3))
    ax.text(*xy, text, ha="center", va="center", fontsize=fs, zorder=4)

# Artificial neuron
fig, ax = plt.subplots(figsize=(5.0, 2.2)); ax.set_axis_off()
ax.set_xlim(0, 10); ax.set_ylim(0, 4.4); ax.set_aspect("equal")
ys = [3.6, 2.5, 0.8]
for i, (y, lab) in enumerate(zip(ys, ["$x_1$", "$x_2$", "$x_n$"])):
    node(ax, (1.0, y), 0.35, lab)
    arrow(ax, (1.35, y), (4.25, 2.2 + (y - 2.2)*0.15))
    ax.text(2.6, y + (2.2 - y)*0.45 + 0.18, ["$w_1$", "$w_2$", "$w_n$"][i], fontsize=9)
ax.text(1.0, 1.65, r"$\vdots$", ha="center", va="center", fontsize=11)
node(ax, (1.0, 4.35 - 4.35), 0.0)
ax.text(4.9, 3.55, "$b$", fontsize=9); arrow(ax, (4.9, 3.4), (4.9, 2.75))
node(ax, (4.9, 2.2), 0.6, r"$\Sigma$", fs=12)
arrow(ax, (5.5, 2.2), (6.5, 2.2)); ax.text(5.65, 2.4, "$z$", fontsize=9)
ax.add_patch(FancyBboxPatch((6.5, 1.65), 1.3, 1.1, boxstyle="round,pad=0.05",
                            fc="white", ec="k", lw=0.8))
xs = np.linspace(-1, 1, 50)
ax.plot(6.6 + 1.1*(xs + 1)/2, 1.85 + 0.7*(np.tanh(3*xs) + 1)/2, "k", lw=0.8)
ax.text(7.15, 1.35, r"$\sigma$", fontsize=9, ha="center")
arrow(ax, (7.85, 2.2), (9.2, 2.2)); ax.text(8.0, 2.45, r"$a=\sigma(z)$", fontsize=9)
save(fig, "fig2_01_neuron")

# Multilayer perceptron 2-4-4-1
fig, ax = plt.subplots(figsize=(5.2, 2.9)); ax.set_axis_off()
layers = [2, 4, 4, 1]; xs = [0.8, 3.0, 5.2, 7.4]
pos = [[(x, 2.0 + (n - 1)/2*0.95 - i*0.95) for i in range(n)] for x, n in zip(xs, layers)]
for l in range(3):
    for p in pos[l]:
        for q in pos[l + 1]:
            ax.plot([p[0], q[0]], [p[1], q[1]], color="0.55", lw=0.5, zorder=1)
labels = [["$x_1$", "$x_2$"], [""]*4, [""]*4, [r"$\hat y$"]]
for l in range(4):
    for p, t in zip(pos[l], labels[l]):
        node(ax, p, 0.28, t, fc="white" if l in (0, 3) else "0.85")
for x, t in zip(xs, ["input layer", "hidden layer 1", "hidden layer 2", "output layer"]):
    ax.text(x, 0.0, t, ha="center", fontsize=8)
ax.text(1.9, 3.75, r"$\mathbf{W}^{[1]},\ \mathbf{b}^{[1]}$", ha="center", fontsize=9)
ax.text(4.1, 3.75, r"$\mathbf{W}^{[2]},\ \mathbf{b}^{[2]}$", ha="center", fontsize=9)
ax.text(6.3, 3.75, r"$\mathbf{W}^{[3]},\ \mathbf{b}^{[3]}$", ha="center", fontsize=9)
ax.set_xlim(0, 8.2); ax.set_ylim(-0.3, 4.1); ax.set_aspect("equal")
save(fig, "fig2_03_mlp")

# AND and XOR
fig, axs = plt.subplots(1, 2, figsize=W2)
P = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
for ax, lab, ttl in [(axs[0], [0, 0, 0, 1], "AND (linearly separable)"),
                     (axs[1], [0, 1, 1, 0], "XOR (not linearly separable)")]:
    for p, c in zip(P, lab):
        ax.plot(*p, "ko" if c else "ks", ms=7, mfc="k" if c else "white")
    ax.set_xlim(-0.4, 1.5); ax.set_ylim(-0.4, 1.5); ax.set_aspect("equal")
    ax.set_xlabel("$x_1$"); ax.set_ylabel("$x_2$"); ax.set_title(ttl, fontsize=9)
xx = np.linspace(-0.4, 1.5, 10)
axs[0].plot(xx, 2 - 2*xx + 0.5, "k--", lw=0.8)    # shifted line 2x1+x2=2.5
axs[0].text(0.95, 1.25, r"$2x_1+x_2=2.5$", fontsize=8)
axs[1].plot(xx, 0.5 - xx, "k--", lw=0.8); axs[1].plot(xx, 1.5 - xx, "k--", lw=0.8)
axs[1].text(-0.35, 1.35, "two lines needed", fontsize=8)
save(fig, "fig2_02_and_xor")

# Activation functions and derivatives
z = np.linspace(-4, 4, 801)
sig = 1/(1 + np.exp(-z))
acts = [("sigmoid", sig, sig*(1 - sig), "-"),
        ("tanh", np.tanh(z), 1 - np.tanh(z)**2, "--"),
        ("ReLU", np.maximum(0, z), (z > 0)*1.0, "-."),
        ("softplus", np.log1p(np.exp(z)), sig, ":"),
        ("SiLU", z*sig, sig*(1 + z*(1 - sig)), (0, (6, 2)))]
fig, axs = plt.subplots(1, 2, figsize=W2)
for name, f, df, ls in acts:
    axs[0].plot(z, f, "k", ls=ls, label=name); axs[1].plot(z, df, "k", ls=ls, label=name)
axs[0].set_ylim(-1.2, 3); axs[0].set_title(r"activation $\sigma(z)$", fontsize=9)
axs[1].set_ylim(-0.2, 1.2); axs[1].set_title(r"derivative $\sigma'(z)$", fontsize=9)
for ax in axs: ax.set_xlabel("$z$"); ax.axhline(0, color="0.6", lw=0.4)
axs[0].legend(loc="upper left")
save(fig, "fig2_04_activations")

# Steep sigmoids and ReLU interpolation
from relu_interpolation import relu_interpolant
fig, axs = plt.subplots(1, 2, figsize=W2)
x = np.linspace(-1, 1, 801)
axs[0].plot(x, (x > 0)*1.0, "k-", lw=1.4, label="step $H(x)$")
for k, ls in [(5, "--"), (20, "-."), (100, ":")]:
    axs[0].plot(x, 1/(1 + np.exp(-k*x)), "k", ls=ls, label=fr"$\sigma({k}x)$")
axs[0].set_xlabel("$x$"); axs[0].legend(loc="upper left")
x = np.linspace(0, np.pi, 801)
axs[1].plot(x, np.sin(x), "k-", lw=1.4, label=r"$\sin x$")
for N, ls in [(4, "--"), (8, ":")]:
    net, _ = relu_interpolant(np.sin, 0.0, np.pi, N)
    axs[1].plot(x, net(x), "k", ls=ls, label=f"ReLU network, {N} units")
    t = np.linspace(0, np.pi, N + 1); axs[1].plot(t, np.sin(t), "ko", ms=3, mfc="white")
axs[1].set_xlabel("$x$"); axs[1].legend(loc="lower center")
save(fig, "fig2_06_uat_constructive")

# Computational graph of f = (x1 x2 + sin x1) exp(-x2)
fig, ax = plt.subplots(figsize=(5.6, 2.4)); ax.set_axis_off()
N = {"x1": (0.6, 2.4, "$v_1=x_1$"), "x2": (0.6, 0.6, "$v_2=x_2$"),
     "v3": (2.6, 1.5, r"$v_3=v_1v_2$"), "v4": (2.6, 2.9, r"$v_4=\sin v_1$"),
     "v6": (2.6, 0.1, r"$v_5=-v_2$"), "v5": (4.6, 2.2, r"$v_6=v_3+v_4$"),
     "v7": (4.6, 0.1, r"$v_7=e^{v_5}$"), "f": (6.6, 1.15, r"$f=v_6v_7$")}
E = [("x1", "v3"), ("x2", "v3"), ("x1", "v4"), ("x2", "v6"), ("v3", "v5"),
     ("v4", "v5"), ("v6", "v7"), ("v5", "f"), ("v7", "f")]
for a, b in E:
    arrow(ax, (N[a][0] + 0.55, N[a][1]), (N[b][0] - 0.6, N[b][1]))
for k, (x0, y0, t) in N.items():
    ax.add_patch(FancyBboxPatch((x0 - 0.6, y0 - 0.22), 1.2, 0.44,
                 boxstyle="round,pad=0.04", fc="0.9" if k in ("x1", "x2") else "white",
                 ec="k", lw=0.7))
    ax.text(x0, y0, t, ha="center", va="center", fontsize=8)
ax.set_xlim(-0.1, 7.4); ax.set_ylim(-0.3, 3.3)
save(fig, "fig2_08_comp_graph")

# Optimiser paths on the ill-conditioned quadratic
from optimisers import gd, momentum, adam
p0 = np.array([1.0, 1.0])
runs = [("GD", gd(p0, 0.07, 100), "s", "-"),
        ("momentum", momentum(p0, 1/9, 4/9, 100), "^", "--"),
        ("Adam", adam(p0, 0.1, 100), "o", ":")]
fig, axs = plt.subplots(1, 2, figsize=W2)
X, Y = np.meshgrid(np.linspace(-1.2, 1.2, 300), np.linspace(-2.1, 2.1, 300))
axs[0].contour(X, Y, 0.5*(X**2 + 25*Y**2), levels=[0.1, 0.5, 2, 5, 12, 25, 45],
               colors="0.65", linewidths=0.5)
for name, path, mk, ls in runs:
    P = np.array(path[:16]); axs[0].plot(P[:, 0], P[:, 1], "k" + mk, ls=ls,
                                        ms=3, mfc="white", lw=0.7, label=name)
axs[0].set_xlabel("$x$"); axs[0].set_ylabel("$y$"); axs[0].legend(loc="lower left")
axs[0].set_title("first 15 iterates", fontsize=9)
f = lambda p: 0.5*(p[0]**2 + 25*p[1]**2)
for name, path, mk, ls in runs:
    axs[1].semilogy([max(f(p), 1e-32) for p in path], "k", ls=ls, label=name)
axs[1].set_xlabel("iteration $k$"); axs[1].set_ylabel("$f(\\mathbf{x}_k)$")
axs[1].legend(loc="lower left")
save(fig, "fig2_10_optimiser_paths")

# Initialisation: activation spread with depth (real run)
import torch
torch.manual_seed(0); torch.set_default_dtype(torch.float64)
n, depth = 50, 10; xin = torch.randn(1000, n)
fig, ax = plt.subplots(figsize=W1)
for (name, std), mk in zip([("$N(0,1)$", 1.0), ("Xavier", (2/(2*n))**0.5),
                            ("$N(0,0.01^2)$", 0.01)], ["s", "o", "^"]):
    a, stds = xin, []
    for l in range(depth):
        a = torch.tanh(a @ (torch.randn(n, n)*std).T); stds.append(a.std().item())
    ax.semilogy(range(1, depth + 1), stds, "k" + mk + "-", ms=4, mfc="white", label=name)
ax.set_xlabel("layer $l$"); ax.set_ylabel("std of activations"); ax.legend(loc="lower left")
save(fig, "fig2_12_initialisation")

# NumPy MLP: training loss and fit (real run of Program 2.14)
from numpy_mlp import train
Pm, hist = train(log=False)
fig, axs = plt.subplots(1, 2, figsize=W2)
axs[0].semilogy(np.arange(1, len(hist) + 1), hist, "k-")
axs[0].set_xlabel("iteration"); axs[0].set_ylabel("mean squared error")
xt = np.linspace(-1, 1, 401)[None, :]
yt = (Pm["W2"] @ np.tanh(Pm["W1"] @ xt + Pm["b1"]) + Pm["b2"]).ravel()
axs[1].plot(xt.ravel(), np.sin(np.pi*xt.ravel()), "k-", lw=1.4, label=r"$\sin\pi x$")
axs[1].plot(xt.ravel(), yt, "k--", label="network")
xd = np.linspace(-1, 1, 41); axs[1].plot(xd, np.sin(np.pi*xd), "ko", ms=2.5, mfc="white",
                                         label="training data")
axs[1].set_xlabel("$x$"); axs[1].legend(loc="upper left")
save(fig, "fig2_13_numpy_mlp")

# tanh versus ReLU derivatives (real run of Program 2.15)
from torch_mlp import fit
xt = torch.linspace(-1, 1, 401).reshape(-1, 1).requires_grad_(True)
fig, axs = plt.subplots(1, 2, figsize=W2)
X = xt.detach().numpy().ravel()
axs[0].plot(X, np.pi*np.cos(np.pi*X), "k-", lw=1.4, label="exact")
axs[1].plot(X, -np.pi**2*np.sin(np.pi*X), "k-", lw=1.4, label="exact")
for name, act, ls in [("tanh", torch.nn.Tanh, "--"), ("ReLU", torch.nn.ReLU, ":")]:
    model, _ = fit(act)
    u = model(xt); ux = torch.autograd.grad(u.sum(), xt, create_graph=True)[0]
    uxx = torch.autograd.grad(ux.sum(), xt, allow_unused=True)[0]
    uxx = torch.zeros_like(xt) if uxx is None else uxx
    axs[0].plot(X, ux.detach().numpy().ravel(), "k", ls=ls, label=name)
    axs[1].plot(X, uxx.detach().numpy().ravel(), "k", ls=ls, label=name)
axs[0].set_title(r"first derivative $u_x$", fontsize=9)
axs[1].set_title(r"second derivative $u_{xx}$", fontsize=9)
for ax in axs: ax.set_xlabel("$x$")
axs[1].legend(loc="upper center")
save(fig, "fig2_14_derivatives")

# SGD regression path and loss (real run of Program 2.12)
xr = np.array([1.0, 2.0, 3.0]); yr = np.array([2.0, 3.9, 6.2]); w = 0.0; ws = [w]
for epoch in range(10):
    for xi, yi in zip(xr, yr):
        w -= 0.05*(w*xi - yi)*xi; ws.append(w)
fig, ax = plt.subplots(figsize=W1)
ax.plot(range(len(ws)), ws, "ko-", ms=3, mfc="white", label="SGD iterates $w_k$")
ax.axhline(np.sum(xr*yr)/np.sum(xr*xr), color="k", ls="--", lw=0.8,
           label="least-squares $w^*$")
ax.set_xlabel("update $k$ (3 updates per epoch)"); ax.set_ylabel("$w$")
ax.legend(loc="lower right")
save(fig, "fig2_09_sgd_regression")

# Vanishing gradients: bound (1/4)^L for sigmoid networks
fig, ax = plt.subplots(figsize=W1)
L = np.arange(1, 21)
ax.semilogy(L, 0.25**L, "ks-", ms=3, mfc="white", label=r"sigmoid: $(1/4)^L$")
ax.semilogy(L, np.ones_like(L, dtype=float), "ko--", ms=3, mfc="white",
            label=r"tanh, ReLU: $1^L$ (at best)")
ax.set_xlabel("number of layers $L$")
ax.set_ylabel(r"bound on $\prod_l \sigma'(z^{[l]})$"); ax.legend(loc="center right")
save(fig, "fig2_05_vanishing")

# Deep ReLU construction of x^2 (Yarotsky): sawtooth functions and f_m
from deep_relu_square import g, f_deep
x = np.linspace(0, 1, 2001)
fig, axs = plt.subplots(1, 2, figsize=W2)
gs = x.copy()
for s, ls in zip(range(1, 4), ["-", "--", ":"]):
    gs = g(gs); axs[0].plot(x, gs, "k", ls=ls, label=f"$g_{s}$")
axs[0].set_xlabel("$x$"); axs[0].legend(loc="upper center", ncol=3)
axs[0].set_ylim(0, 1.25)
axs[1].plot(x, x**2, "k-", lw=1.4, label="$x^2$")
for m, ls in [(1, "--"), (2, ":")]:
    axs[1].plot(x, f_deep(x, m), "k", ls=ls, label=f"$f_{m}$")
axs[1].set_xlabel("$x$"); axs[1].legend(loc="upper left")
save(fig, "fig2_07_deep_relu")

# Adam versus Adam + L-BFGS (real run)
from lbfgs_adam import run
_, h1 = run(3000, 0); _, h2 = run(1000, 2000)
fig, ax = plt.subplots(figsize=W1)
ax.semilogy(np.arange(1, 3001), h1, "k-", lw=0.8, label="Adam")
ax.semilogy(np.arange(1, 3001), h2, "k--", lw=1.0, label="Adam, then L-BFGS")
ax.axvline(1000, color="0.6", lw=0.5)
ax.set_xlabel("iteration"); ax.set_ylabel("mean squared error")
ax.legend(loc="upper right")
save(fig, "fig2_11_lbfgs")

# Overfitting: training and validation error (real run)
import overfitting as ovf
fig, axs = plt.subplots(1, 2, figsize=W2)
models = {}
for lam, ls in [(0.0, "-"), (1e-3, "--")]:
    model, hist = ovf.train(lam); models[lam] = model
    H = np.array(hist)
    lab = r"$\lambda=0$" if lam == 0 else r"$\lambda=10^{-3}$"
    axs[0].semilogy(H[:, 0], np.maximum(H[:, 1], 1e-12), ls=ls, lw=0.6,
                    color="0.55", label=lab + ", training")
    axs[0].semilogy(H[:, 0], H[:, 2], "k", ls=ls, label=lab + ", validation")
axs[0].set_ylim(1e-4, 1); axs[0].set_xlabel("iteration"); axs[0].set_ylabel("MSE")
axs[0].legend(loc="upper right", fontsize=7)
xv = ovf.xva.numpy().ravel()
axs[1].plot(xv, np.sin(np.pi*xv), "k-", lw=1.4, label=r"$\sin\pi x$")
with torch.no_grad():
    axs[1].plot(xv, models[0.0](ovf.xva).numpy().ravel(), "k:", label=r"$\lambda=0$")
    axs[1].plot(xv, models[1e-3](ovf.xva).numpy().ravel(), "k--", label=r"$\lambda=10^{-3}$")
axs[1].plot(ovf.xtr.numpy().ravel(), ovf.ytr.numpy().ravel(), "ko", ms=3, mfc="white",
            label="noisy data")
axs[1].set_xlabel("$x$"); axs[1].legend(loc="upper left", fontsize=7)
save(fig, "fig2_15_overfitting")
print("figures written to", OUT)
