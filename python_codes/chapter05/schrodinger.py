# Program 5.11: the focusing nonlinear Schroedinger equation
#   i h_t + h_xx/2 + |h|^2 h = 0   on [-5, 7] x [0, 2]
# and the exact moving soliton h = sech(x - v t) exp(i(v x + (1 - v^2) t/2)),
# v = 1, as initial and boundary data.  The PINN
# has two outputs (real and imaginary parts), a hard initial condition
# and soft Dirichlet data.  Classical comparison: split-step Fourier.
import math, numpy as np, torch
from pde_pinn import mlp, sobol, D, lap, train

v, a, b, T = 1.0, -5.0, 7.0, 2.0
def exact_np(x, t):
    return np.exp(1j*(v*x + (1 - v*v)*t/2))/np.cosh(x - v*t)
def exact(X):
    x, t = X[:, :1], X[:, 1:]; ph = v*x + (1 - v*v)*t/2; s = 1/torch.cosh(x - v*t)
    return s*torch.cos(ph), s*torch.sin(ph)
X = sobol(4096, [a, 0], [b, T])
tb = torch.linspace(0, T, 101).reshape(-1, 1)
Xb = torch.cat([torch.cat([a + 0*tb, tb], 1), torch.cat([b + 0*tb, tb], 1)])
pb, qb = exact(Xb)
net = mlp(n_out=2, width=40, depth=4, seed=0)
def h(X):
    p0, q0 = exact(torch.cat([X[:, :1], 0*X[:, 1:]], 1)); N = net(torch.cat([(X[:, :1] - 1)/6, X[:, 1:]/T], 1))
    return p0 + X[:, 1:]*N[:, :1], q0 + X[:, 1:]*N[:, 1:]
def loss():
    p, q = h(X); m = p*p + q*q
    rp = -D(q, X, 1) + 0.5*lap(p, X, dims=[0]) + m*p        # real part
    rq = D(p, X, 1) + 0.5*lap(q, X, dims=[0]) + m*q         # imaginary part
    P, Q = h(Xb)
    return torch.mean(rp**2 + rq**2) + torch.mean((P - pb)**2 + (Q - qb)**2)
hist = train(net.parameters(), loss, adam=3000, lbfgs=2000)
xs = np.linspace(a, b, 241); ts = np.linspace(0, T, 41)
G = torch.tensor(np.stack(np.meshgrid(xs, ts, indexing="ij"), -1).reshape(-1, 2))
with torch.no_grad():
    p, q = h(G); H = (p + 1j*q).numpy().reshape(241, 41)
Hex = exact_np(xs[:, None], ts[None, :])
dx = xs[1] - xs[0]; mass = (np.abs(H)**2).sum(0)*dx
print(f"PINN: final loss {hist[-1]:.3e}, {len(hist)} loss evaluations")
print(f"      max |h - h_exact| {np.abs(H - Hex).max():.3e}, at t = 2: {np.abs(H[:, -1] - Hex[:, -1]).max():.3e}")
print(f"      max error in |h| {np.abs(np.abs(H) - np.abs(Hex)).max():.3e}, "
      f"mass on [-5,7] at t = 0, 2: {mass[0]:.4f}, {mass[-1]:.4f}")

def split_step(n, dt, L=40.0):
    """Strang splitting with the FFT on the periodic interval [-L/2, L/2)."""
    xg = -L/2 + L*np.arange(n)/n; k = 2*np.pi*np.fft.fftfreq(n, L/n)
    w = exact_np(xg, 0.0); m = int(round(T/dt))
    half = np.exp(-0.25j*k*k*dt)
    for _ in range(m):
        w = np.fft.ifft(half*np.fft.fft(w)); w = w*np.exp(1j*np.abs(w)**2*dt)
        w = np.fft.ifft(half*np.fft.fft(w))
    sel = (xg >= a) & (xg <= b)
    return np.abs(w[sel] - exact_np(xg[sel], T)).max()
print("split-step Fourier on [-20, 20):   n      dt      max error at t = 2")
for n, dt in ((256, 0.01), (256, 0.005), (512, 0.0025)):
    print(f"                                  {n:4d}   {dt:.4f}    {split_step(n, dt):.3e}")
np.savez("../../numerical_results/chapter05/schrodinger_data.npz", x=xs, t=ts, H=np.abs(H), Hex=np.abs(Hex))
