# Program 7.1: shared tools for the Chapter 7 programs: a tanh network, the
# Adam + L-BFGS training loop of Chapters 4-6, a derivative helper and a
# reproducible Gaussian random field sampler (used for operator learning).
import time, numpy as np, torch
torch.set_default_dtype(torch.float64); torch.set_num_threads(1)

def mlp(n_in=1, n_out=1, width=20, depth=3, seed=0, act=torch.nn.Tanh):
    """Fully connected network n_in -> width x depth -> n_out."""
    torch.manual_seed(seed)
    layers, d = [], n_in
    for _ in range(depth):
        layers += [torch.nn.Linear(d, width), act()]; d = width
    layers.append(torch.nn.Linear(d, n_out))
    return torch.nn.Sequential(*layers)

def train(params, loss_fn, adam=2000, lr=1e-3, lbfgs=1000, callback=None):
    """Adam then L-BFGS; returns the loss history (one entry per evaluation).
    callback(it) is called after every Adam step (used for resampling)."""
    params, hist = list(params), []
    opt = torch.optim.Adam(params, lr=lr)
    for it in range(adam):
        opt.zero_grad(); L = loss_fn(); L.backward(); opt.step(); hist.append(L.item())
        if callback: callback(it)
    if lbfgs:
        opt = torch.optim.LBFGS(params, lr=1.0, max_iter=lbfgs, tolerance_grad=1e-12,
                                tolerance_change=1e-15, history_size=50,
                                line_search_fn="strong_wolfe")
        def closure():
            opt.zero_grad(); L = loss_fn(); L.backward(); hist.append(L.item()); return L
        opt.step(closure)
    return hist

def d(u, x):
    """Derivative of the column u with respect to the column x."""
    return torch.autograd.grad(u.sum(), x, create_graph=True)[0]

def grf(n, x, ell, seed=0, periodic=False):
    """n samples of a zero-mean Gaussian random field on the points x with
    squared-exponential covariance exp(-r^2/(2 ell^2)) (periodic distance
    on [0, 1) if periodic=True)."""
    r = np.abs(x[:, None] - x[None, :])
    if periodic: r = np.minimum(r, 1 - r)
    C = np.exp(-r**2/(2*ell**2)) + 1e-10*np.eye(len(x))
    w, V = np.linalg.eigh(C); L = V*np.sqrt(np.clip(w, 0, None))
    return np.random.default_rng(seed).standard_normal((n, len(x))) @ L.T

class Timer:
    def __enter__(self): self.t = time.time(); return self
    def __exit__(self, *a): self.s = time.time() - self.t

if __name__ == "__main__":
    x = torch.linspace(0, 1, 11).reshape(-1, 1).requires_grad_(True)
    print(f"d(sin x)/dx - cos x: max {(d(torch.sin(x), x) - torch.cos(x)).abs().max().item():.1e}")
    net = mlp(); print(f"parameters of the default network: {sum(p.numel() for p in net.parameters())}")
    F = grf(2000, np.linspace(0, 1, 101), 0.2)
    print(f"GRF, 2000 samples: mean {F.mean():.3f}, variance at x = 0.5 {F[:, 50].var():.3f}")
