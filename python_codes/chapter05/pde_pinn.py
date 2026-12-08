# Program 5.1: a small library for PINNs for PDEs.  Networks R^d -> R^m,
# partial derivatives by automatic differentiation, collocation points,
# and training by Adam followed by L-BFGS.  Imported by the other
# Chapter 5 programs.
import math, torch
torch.set_default_dtype(torch.float64); torch.set_num_threads(1)

def mlp(n_in=2, n_out=1, width=32, depth=3, seed=0):
    """Fully connected tanh network n_in -> width x depth -> n_out."""
    torch.manual_seed(seed)
    layers, d = [], n_in
    for _ in range(depth):
        layers += [torch.nn.Linear(d, width), torch.nn.Tanh()]; d = width
    layers.append(torch.nn.Linear(d, n_out))
    return torch.nn.Sequential(*layers)

def grid(n, lo=(0.0, 0.0), hi=(1.0, 1.0), interior=True):
    """Tensor-product grid with n points per direction (interior only if
    interior=True), as an (n^d, d) tensor that requires gradients."""
    axes = []
    for a, b in zip(lo, hi):
        s = torch.linspace(a, b, n + 2 if interior else n)
        axes.append(s[1:-1] if interior else s)
    G = torch.meshgrid(*axes, indexing="ij")
    return torch.stack([g.reshape(-1) for g in G], 1).requires_grad_(True)

def sobol(n, lo, hi, seed=0):
    """n scrambled Sobol points in the box [lo, hi] (requires gradients)."""
    eng = torch.quasirandom.SobolEngine(len(lo), scramble=True, seed=seed)
    P = eng.draw(n).to(torch.float64)
    lo, hi = torch.tensor(lo), torch.tensor(hi)
    return (lo + (hi - lo)*P).requires_grad_(True)

def D(u, X, k):
    """Partial derivative of the column u with respect to coordinate k."""
    return torch.autograd.grad(u.sum(), X, create_graph=True)[0][:, k:k+1]

def lap(u, X, dims=None):
    """Laplacian of u with respect to the coordinates listed in dims."""
    g = torch.autograd.grad(u.sum(), X, create_graph=True)[0]
    dims = range(X.shape[1]) if dims is None else dims
    return sum(torch.autograd.grad(g[:, k].sum(), X, create_graph=True)[0][:, k:k+1]
               for k in dims)

def train(params, loss_fn, adam=2000, lr=1e-3, lbfgs=500):
    """Minimise loss_fn() by Adam, then L-BFGS; return the loss history
    (one entry per loss evaluation)."""
    params, hist = list(params), []
    opt = torch.optim.Adam(params, lr=lr)
    for _ in range(adam):
        opt.zero_grad(); L = loss_fn(); L.backward(); opt.step()
        hist.append(L.item())
    if lbfgs:
        opt = torch.optim.LBFGS(params, lr=1.0, max_iter=lbfgs,
                                tolerance_grad=1e-12, tolerance_change=1e-15,
                                history_size=50, line_search_fn="strong_wolfe")
        def closure():
            opt.zero_grad(); L = loss_fn(); L.backward()
            hist.append(L.item()); return L
        opt.step(closure)
    return hist

def max_error(u_fn, exact, X):
    """Maximum of |u_fn - exact| at the test points X (no gradients)."""
    with torch.no_grad():
        return (u_fn(X) - exact(X)).abs().max().item()

def rel_l2(u_fn, exact, X):
    """Relative L2 error ||u_fn - exact|| / ||exact|| at the points X."""
    with torch.no_grad():
        e, u = u_fn(X) - exact(X), exact(X)
        return (e.norm()/u.norm()).item()

if __name__ == "__main__":
    # self-test: -Laplace u = 2 pi^2 sin(pi x) sin(pi y) on the unit square
    # with the hard constraint u = x(1-x)y(1-y) N(x, y)
    import time
    pi = math.pi
    net = mlp(width=20, depth=2)
    u = lambda X: X[:, :1]*(1 - X[:, :1])*X[:, 1:]*(1 - X[:, 1:])*net(X)
    X = grid(16)
    f = lambda X: 2*pi**2*torch.sin(pi*X[:, :1])*torch.sin(pi*X[:, 1:])
    t0 = time.perf_counter()
    h = train(net.parameters(), lambda: torch.mean((-lap(u(X), X) - f(X))**2),
              adam=1000, lbfgs=300)
    Xt = grid(101, interior=False)
    ex = lambda X: torch.sin(pi*X[:, :1])*torch.sin(pi*X[:, 1:])
    print(f"self-test: final loss {h[-1]:.3e}, max error {max_error(u, ex, Xt):.3e}, "
          f"{len(h)} loss evaluations")
