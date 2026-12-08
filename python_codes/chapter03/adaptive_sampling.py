# Program 3.8: residual-based adaptive distribution (RAD) of collocation
# points for -u'' = f on (0,1) with a steep interior layer,
#   exact u(x) = tanh(a (x - 1/2)),  a = 40,  hard boundary constraints.
# Every 1000 iterations the N points are redrawn from the density
#   p(x) ~ |r(x)| / mean|r| + 1     (Wu et al., 2023, with k = c = 1).
import torch
torch.set_default_dtype(torch.float64); torch.set_num_threads(1)

a = 40.0
u_ex = lambda x: torch.tanh(a*(x - 0.5))
def f(x):                                     # f = -u'' of the exact solution
    s = torch.tanh(a*(x - 0.5)); return 2*a**2*s*(1 - s**2)
g = lambda x: u_ex(torch.zeros(1))*(1 - x) + u_ex(torch.ones(1))*x   # BC lift

def residual(u, x):
    x = x.clone().requires_grad_(True)
    du = torch.autograd.grad(u(x).sum(), x, create_graph=True)[0]
    d2u = torch.autograd.grad(du.sum(), x, create_graph=True)[0]
    return -d2u - f(x)

def run(N, adaptive, rounds=5, iters=1000, seed=0):
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    net = torch.nn.Sequential(torch.nn.Linear(1, 30), torch.nn.Tanh(),
                              torch.nn.Linear(30, 30), torch.nn.Tanh(),
                              torch.nn.Linear(30, 1))
    u = lambda x: g(x) + x*(1 - x)*net(x)
    x_col = (torch.arange(1, N + 1)/(N + 1)).reshape(-1, 1)   # start uniform
    x_cand = torch.linspace(0, 1, 1001)[1:-1].reshape(-1, 1)   # candidate pool
    opt = torch.optim.Adam(net.parameters(), lr=2e-3)
    for r in range(rounds + 1):
        for it in range(iters):
            loss = torch.mean(residual(u, x_col)**2)
            opt.zero_grad(); loss.backward(); opt.step()
        if adaptive and r < rounds:                # redraw the points
            res = residual(u, x_cand).detach().abs().ravel()
            p = res/res.mean() + 1.0
            idx = torch.multinomial(p/p.sum(), N, replacement=False, generator=gen)
            x_col = x_cand[idx]
    xt = torch.linspace(0, 1, 2001).reshape(-1, 1)
    with torch.no_grad():
        err = (u(xt) - u_ex(xt)).abs().max().item()
    return err, x_col, u

if __name__ == "__main__":
    print("max error after 6000 Adam iterations (layer width ~ 1/a = 0.025)")
    print("   N    uniform     RAD      RAD points with |x - 0.5| < 0.1")
    for N in (24, 32, 48):
        e_u, _, _ = run(N, False)
        e_a, xc, _ = run(N, True)
        frac = ((xc - 0.5).abs() < 0.1).double().mean().item()
        print(f"  {N:3d}  {e_u:.3e}  {e_a:.3e}        {frac:.2f}")
