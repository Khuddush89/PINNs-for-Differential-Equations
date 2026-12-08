# Program 3.5: data + residual loss.  Identify the rate k in u' = -k u from
# ten noisy observations of u(t) = exp(-2t); k is a trainable parameter.
import math, numpy as np, torch
torch.set_default_dtype(torch.float64); torch.set_num_threads(1)

torch.manual_seed(1)
t_d = torch.linspace(0, 1.8, 10).reshape(-1, 1)            # data times
u_d = torch.exp(-2*t_d) + 0.01*torch.randn_like(t_d)       # noisy data

def train(iters=5000, seed=0, log=False):
    torch.manual_seed(seed)
    net = torch.nn.Sequential(torch.nn.Linear(1, 20), torch.nn.Tanh(),
                              torch.nn.Linear(20, 20), torch.nn.Tanh(),
                              torch.nn.Linear(20, 1))
    k = torch.nn.Parameter(torch.tensor(0.5))             # initial guess
    t_r = torch.linspace(0, 2, 50).reshape(-1, 1).requires_grad_(True)
    opt = torch.optim.Adam(list(net.parameters()) + [k], lr=1e-2)
    ks = []
    for it in range(1, iters + 1):
        L_d = torch.mean((net(t_d) - u_d)**2)             # data misfit
        u = net(t_r)
        du = torch.autograd.grad(u.sum(), t_r, create_graph=True)[0]
        L_r = torch.mean((du + k*u)**2)                   # physics residual
        loss = L_d + L_r
        opt.zero_grad(); loss.backward(); opt.step()
        ks.append(k.item())
        if log and it in (1, 500, 1000, 2000, 5000):
            print(f"iteration {it:4d}: k = {k.item():.4f}, L_d = {L_d.item():.2e}, "
                  f"L_r = {L_r.item():.2e}")
    return net, ks

if __name__ == "__main__":
    print(f"noise level: rms = {torch.sqrt(torch.mean((u_d - torch.exp(-2*t_d))**2)).item():.4f}")
    net, ks = train(log=True)
    print(f"identified k = {ks[-1]:.4f}  (true value 2)")
    # reference: least-squares fit of the exact model exp(-k t) to the data
    from scipy.optimize import minimize_scalar
    td, ud = t_d.numpy().ravel(), u_d.numpy().ravel()
    fit = minimize_scalar(lambda q: ((np.exp(-q*td) - ud)**2).sum(),
                          bounds=(0.5, 4.0), method="bounded",
                          options={"xatol": 1e-10})
    print(f"least-squares fit of exp(-k t) to the same data: k = {fit.x:.4f}")
