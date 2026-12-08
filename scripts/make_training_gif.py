"""Make assets/pinn_training.gif: a small PINN learning the damped oscillator
    u'' + 0.4 u' + 4 u = 0,  u(0) = 1,  u'(0) = 0,  0 <= t <= 6.
The trial function u = 1 + t^2 N(t) satisfies both initial conditions exactly,
so the loss is the mean squared residual at 200 collocation points.
Training: 4000 Adam steps, then 40 x 20 L-BFGS iterations (one frame each).
Run from the repository root:  python scripts/make_training_gif.py"""
import math, pathlib
import numpy as np, torch, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter

torch.manual_seed(0); torch.set_default_dtype(torch.float64); torch.set_num_threads(1)
OUT = pathlib.Path(__file__).resolve().parents[1] / "assets" / "pinn_training.gif"
c, k, T = 0.4, 4.0, 6.0
w = math.sqrt(k - c * c / 4)
exact = lambda t: np.exp(-c * t / 2) * (np.cos(w * t) + c / (2 * w) * np.sin(w * t))

net = torch.nn.Sequential(torch.nn.Linear(1, 32), torch.nn.Tanh(),
                          torch.nn.Linear(32, 32), torch.nn.Tanh(), torch.nn.Linear(32, 1))
u = lambda t: 1 + t**2 * net(t / T)
t_col = torch.linspace(0, T, 200).reshape(-1, 1).requires_grad_(True)
t_plot = np.linspace(0, T, 400)
opt = torch.optim.Adam(net.parameters(), lr=3e-3)

def loss_fn():
    y = u(t_col)
    dy = torch.autograd.grad(y.sum(), t_col, create_graph=True)[0]
    d2y = torch.autograd.grad(dy.sum(), t_col, create_graph=True)[0]
    return ((d2y + c * dy + k * y)**2).mean()

frames, history = [], []
def snapshot(step):
    with torch.no_grad():
        pred = u(torch.tensor(t_plot).reshape(-1, 1)).numpy().ravel()
    frames.append((step, pred, history[-1]))

for step in range(4000):                      # phase 1: Adam
    opt.zero_grad(); loss = loss_fn(); loss.backward(); opt.step()
    history.append(loss.item())
    if step % 200 == 0: snapshot(step)
lbfgs = torch.optim.LBFGS(net.parameters(), lr=1, max_iter=20, history_size=50,
                          line_search_fn="strong_wolfe")
def closure():
    lbfgs.zero_grad(); loss = loss_fn(); loss.backward(); return loss
for outer in range(40):                       # phase 2: L-BFGS, 20 iterations per frame
    lbfgs.step(closure); history.append(loss_fn().item()); snapshot(len(history) - 1)
err = np.abs(frames[-1][1] - exact(t_plot)).max()
print(f"final loss {history[-1]:.3e}, max error {err:.3e}, {len(frames)} frames")

fig, (ax, bx) = plt.subplots(1, 2, figsize=(8.4, 3.2), dpi=90,
                             gridspec_kw={"width_ratios": [1.7, 1]})
fig.patch.set_facecolor("#0d1117")
for a in (ax, bx):
    a.set_facecolor("#161b22"); a.tick_params(colors="#c9d1d9")
    for s in a.spines.values(): s.set_color("#30363d")
ax.plot(t_plot, exact(t_plot), color="#58a6ff", lw=2.5, label="exact")
line, = ax.plot([], [], color="#ff7b72", lw=2.2, ls="--", label="PINN")
ax.set_xlim(0, T); ax.set_ylim(-1.1, 1.3)
ax.set_xlabel("t", color="#c9d1d9"); ax.set_ylabel("u(t)", color="#c9d1d9")
ax.legend(loc="upper right", facecolor="#161b22", labelcolor="#c9d1d9", edgecolor="#30363d")
title = ax.set_title("", color="#f0f6fc", fontsize=11)
bx.set_yscale("log"); bx.set_xlim(0, len(history)); bx.set_ylim(min(history) / 3, max(history) * 3)
bx.set_xlabel("4000 Adam steps, then 40 L-BFGS rounds", color="#c9d1d9"); bx.set_title("residual loss", color="#f0f6fc", fontsize=11)
curve, = bx.plot([], [], color="#d2a8ff", lw=1.6)
dot, = bx.plot([], [], "o", color="#ffa657")
fig.tight_layout()

def draw(i):
    step, pred, loss = frames[i]
    line.set_data(t_plot, pred)
    title.set_text(f"u'' + 0.4u' + 4u = 0   record {step:4d}   loss {loss:.1e}")
    curve.set_data(np.arange(step + 1), history[:step + 1]); dot.set_data([step], [loss])
    return line, title, curve, dot

anim = FuncAnimation(fig, draw, frames=len(frames), blit=False)
anim.save(OUT, writer=PillowWriter(fps=8))
print("wrote", OUT)
