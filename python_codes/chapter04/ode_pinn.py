# Program 4.1: a small library for PINNs for ODEs.  Networks t -> R^m,
# derivatives by automatic differentiation, and training by Adam
# followed by L-BFGS.  Imported by the other Chapter 4 programs.
import math, torch
torch.set_default_dtype(torch.float64); torch.set_num_threads(1)

def mlp(n_in=1, n_out=1, width=32, depth=2, seed=0):
    """Fully connected tanh network n_in -> width x depth -> n_out."""
    torch.manual_seed(seed)
    layers, d = [], n_in
    for _ in range(depth):
        layers += [torch.nn.Linear(d, width), torch.nn.Tanh()]; d = width
    layers.append(torch.nn.Linear(d, n_out))
    return torch.nn.Sequential(*layers)

def points(a, b, n):
    """n equispaced collocation points on [a, b] as an (n, 1) tensor."""
    return torch.linspace(a, b, n).reshape(-1, 1).requires_grad_(True)

def d(u, t):
    """Derivative du/dt of a column u(t) (keeps the graph for training)."""
    return torch.autograd.grad(u.sum(), t, create_graph=True)[0]

def train(params, loss_fn, adam=3000, lr=1e-3, lbfgs=500):
    """Minimise loss_fn() by Adam, then L-BFGS; return the loss history."""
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

def causal_loss(r2, M, eps):
    """Causal weighting of the squared residuals r2 (ordered in time):
    split them into M consecutive chunks with mean losses L_1..L_M and
    weight chunk i by exp(-eps (L_1 + ... + L_{i-1})), held fixed."""
    L = r2.reshape(M, -1).mean(dim=1)
    w = torch.exp(-eps*torch.cumsum(torch.cat([L.new_zeros(1), L[:-1]]), 0))
    return torch.mean(w.detach()*L)

def max_error(u_fn, exact, a, b, n=2001):
    """Maximum of |u_fn - exact| on n equispaced test points of [a, b]."""
    t = torch.linspace(a, b, n).reshape(-1, 1)
    with torch.no_grad():
        return (u_fn(t) - exact(t)).abs().max().item()

if __name__ == "__main__":
    # self-test: u' = -u, u(0) = 1 on [0, 1] with the hard constraint
    # u = 1 + t N(t); exact solution exp(-t)
    net = mlp(width=20, depth=2)
    u = lambda t: 1 + t*net(t)
    t = points(0, 1, 32)
    loss = lambda: torch.mean((d(u(t), t) + u(t))**2)
    hist = train(net.parameters(), loss, adam=2000, lbfgs=200)
    print(f"final loss {hist[-1]:.3e} after {len(hist)} evaluations")
    print(f"max error  {max_error(u, lambda s: torch.exp(-s), 0, 1):.3e}")
