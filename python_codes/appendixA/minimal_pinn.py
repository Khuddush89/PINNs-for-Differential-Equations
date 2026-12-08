import torch
torch.manual_seed(0); torch.set_default_dtype(torch.float64)
net = torch.nn.Sequential(torch.nn.Linear(1, 20), torch.nn.Tanh(),
                          torch.nn.Linear(20, 20), torch.nn.Tanh(), torch.nn.Linear(20, 1))
t = torch.linspace(0, 2, 50).reshape(-1, 1).requires_grad_(True)
u = lambda t: 1 + t*net(t)                   # u(0) = 1 built in
def loss():
    U = u(t); dU = torch.autograd.grad(U.sum(), t, create_graph=True)[0]
    return torch.mean((dU + U)**2)           # residual of u' = -u
opt = torch.optim.Adam(net.parameters(), lr=1e-3)
for it in range(2000):
    opt.zero_grad(); L = loss(); L.backward(); opt.step()
opt = torch.optim.LBFGS(net.parameters(), max_iter=500, line_search_fn="strong_wolfe")
def closure():
    opt.zero_grad(); L = loss(); L.backward(); return L
opt.step(closure)
tt = torch.linspace(0, 2, 201).reshape(-1, 1)
with torch.no_grad(): err = (u(tt) - torch.exp(-tt)).abs().max().item()
print(f"loss {loss().item():.1e}, max error {err:.1e}")
