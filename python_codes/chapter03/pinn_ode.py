# Program 3.4: a first complete PINN.  Solve u'(t) = -u(t), u(0) = 1 on
# [0, 2] (exact u = exp(-t)) with a 1-20-20-1 tanh network; the initial
# condition is imposed softly by a penalty term in the loss.
import math, torch
torch.set_default_dtype(torch.float64); torch.set_num_threads(1)

def train(iters=5000, n_col=32, lr=1e-3, lam=1.0, seed=0, log=False):
    torch.manual_seed(seed)
    net = torch.nn.Sequential(torch.nn.Linear(1, 20), torch.nn.Tanh(),
                              torch.nn.Linear(20, 20), torch.nn.Tanh(),
                              torch.nn.Linear(20, 1))
    t = torch.linspace(0, 2, n_col).reshape(-1, 1).requires_grad_(True)
    t0 = torch.zeros(1, 1)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    hist = []
    for k in range(1, iters + 1):
        u = net(t)
        du = torch.autograd.grad(u.sum(), t, create_graph=True)[0]
        L_r = torch.mean((du + u)**2)             # residual of u' + u = 0
        L_ic = torch.mean((net(t0) - 1.0)**2)     # initial condition u(0) = 1
        loss = L_r + lam*L_ic
        opt.zero_grad(); loss.backward(); opt.step()
        # Store pre-update losses for the step that just ran.
        hist.append((L_r.item(), L_ic.item()))
        if log and k in (1, 100, 1000, 5000):
            print(f"iteration {k:4d}: L_r = {L_r.item():.3e}, L_ic = {L_ic.item():.3e}")
    return net, hist

if __name__ == "__main__":
    net, _ = train(log=True)
    print("   t      u_theta(t)    exp(-t)     error")
    with torch.no_grad():
        for s in (0.0, 0.5, 1.0, 1.5, 2.0):
            us = net(torch.tensor([[s]])).item()
            print(f"  {s:.1f}    {us:.6f}    {math.exp(-s):.6f}   {us - math.exp(-s): .2e}")
        tt = torch.linspace(0, 2, 2001).reshape(-1, 1)
        print(f"max error on [0,2]: {(net(tt) - torch.exp(-tt)).abs().max().item():.3e}")
