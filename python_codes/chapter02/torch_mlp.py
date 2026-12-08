# Program 2.18: a PyTorch network (nn.Module) fitted to sin(pi x);
# accuracy of the network and of its first two x-derivatives
import math, torch
torch.set_default_dtype(torch.float64); torch.set_num_threads(1)

class MLP(torch.nn.Module):
    def __init__(self, act, width=32, depth=2):
        super().__init__()
        layers, n_in = [], 1
        for _ in range(depth):
            layers += [torch.nn.Linear(n_in, width), act()]; n_in = width
        layers.append(torch.nn.Linear(n_in, 1))
        self.net = torch.nn.Sequential(*layers)
    def forward(self, x):
        return self.net(x)

def fit(act, iters=4000, seed=0):
    torch.manual_seed(seed)
    model = MLP(act)
    x = torch.linspace(-1, 1, 101).reshape(-1, 1)
    y = torch.sin(math.pi*x)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    for k in range(iters):
        loss = torch.mean((model(x) - y)**2)
        opt.zero_grad(); loss.backward(); opt.step()
    return model, loss.item()

if __name__ == "__main__":
    xt = torch.linspace(-1, 1, 401).reshape(-1, 1).requires_grad_(True)
    print("act    final loss   max err u   max err u_x   max err u_xx")
    for name, act in [("tanh", torch.nn.Tanh), ("ReLU", torch.nn.ReLU)]:
        model, L = fit(act)
        u = model(xt)
        ux = torch.autograd.grad(u.sum(), xt, create_graph=True)[0]
        uxx = torch.autograd.grad(ux.sum(), xt, allow_unused=True)[0]
        if uxx is None:
            uxx = torch.zeros_like(xt)
        X = xt.detach(); pi = math.pi
        e0 = (u - torch.sin(pi*X)).abs().max().item()
        e1 = (ux - pi*torch.cos(pi*X)).abs().max().item()
        e2 = (uxx + pi**2*torch.sin(pi*X)).abs().max().item()
        print(f"{name:5s}  {L:.3e}   {e0:.3e}   {e1:.3e}     {e2:.3e}")
