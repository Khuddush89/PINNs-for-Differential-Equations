# Program 3.11: a configurable PINN for the 1-D Poisson problem
#   -u''(x) = f(x) on (0,1),  u(0) = u(1) = 0,  f = (k pi)^2 sin(k pi x),
# exact solution u(x) = sin(k pi x).  Used by the experiments of Secs. 3.5-3.7.
import math, torch
torch.set_default_dtype(torch.float64); torch.set_num_threads(1)

def mlp(width, depth, act):
    layers, n = [], 1
    for _ in range(depth):
        layers += [torch.nn.Linear(n, width), act()]; n = width
    return torch.nn.Sequential(*layers, torch.nn.Linear(n, 1))

def train_poisson(width=20, depth=2, act=torch.nn.Tanh, lr=1e-3, n_col=64,
                  iters=3000, hard=True, lam_b=1.0, k=1, seed=0, x_col=None):
    torch.manual_seed(seed)
    net = mlp(width, depth, act)
    # trial solution: hard constraint u = x(1-x) N(x), or soft u = N(x)
    u = (lambda x: x*(1 - x)*net(x)) if hard else net
    f = lambda x: (k*math.pi)**2*torch.sin(k*math.pi*x)
    if x_col is None:                             # uniform interior grid
        x_col = (torch.arange(1, n_col + 1)/(n_col + 1)).reshape(-1, 1)
    x_col = x_col.clone().requires_grad_(True)
    xb = torch.tensor([[0.0], [1.0]])
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    hist = []
    for it in range(iters):
        ux = u(x_col)
        du = torch.autograd.grad(ux.sum(), x_col, create_graph=True)[0]
        d2u = torch.autograd.grad(du.sum(), x_col, create_graph=True)[0]
        loss_r = torch.mean((-d2u - f(x_col))**2)          # residual loss
        loss_b = torch.mean(u(xb)**2) if not hard else torch.tensor(0.0)
        loss = loss_r + lam_b*loss_b
        opt.zero_grad(); loss.backward(); opt.step()
        hist.append(loss.item())
    return u, hist

def errors(u, k=1):
    x = torch.linspace(0, 1, 1001).reshape(-1, 1)
    with torch.no_grad():
        e = u(x) - torch.sin(k*math.pi*x)
        ex = torch.sin(k*math.pi*x)
    rel = (torch.sqrt(torch.mean(e**2))/torch.sqrt(torch.mean(ex**2))).item()
    return rel, e.abs().max().item()

def test_residual(u, k=1):
    """root-mean-square PDE residual on 1001 test points"""
    x = torch.linspace(0, 1, 1001).reshape(-1, 1).requires_grad_(True)
    du = torch.autograd.grad(u(x).sum(), x, create_graph=True)[0]
    d2u = torch.autograd.grad(du.sum(), x)[0]
    r = -d2u - (k*math.pi)**2*torch.sin(k*math.pi*x)
    return torch.sqrt(torch.mean(r**2)).item()

class Sine(torch.nn.Module):
    def forward(self, z): return torch.sin(z)
