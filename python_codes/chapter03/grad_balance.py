# Program 3.6: gradient statistics of the residual and boundary losses for the
# soft-constrained Poisson PINN of Program poisson1d, and training with the
# learning-rate-annealing weight of Wang, Teng and Perdikaris (2021):
#   lam_hat = max|grad L_r| / mean|grad L_b|,  lam <- (1 - alpha) lam + alpha lam_hat
import math, torch
from poisson1d import mlp, errors
torch.set_default_dtype(torch.float64); torch.set_num_threads(1)

x = (torch.arange(1, 65)/65).reshape(-1, 1).requires_grad_(True)
xb = torch.tensor([[0.0], [1.0]])

def terms(net):
    u = net(x)
    du = torch.autograd.grad(u.sum(), x, create_graph=True)[0]
    d2u = torch.autograd.grad(du.sum(), x, create_graph=True)[0]
    L_r = torch.mean((-d2u - math.pi**2*torch.sin(math.pi*x))**2)
    L_b = torch.mean(net(xb)**2)
    return L_r, L_b

def grads(net, L):
    ps = list(net.parameters())
    g = torch.autograd.grad(L, ps, retain_graph=True, allow_unused=True)
    # the output bias does not enter u'', so its residual gradient is None
    return torch.cat([(v if v is not None else torch.zeros_like(p)).ravel()
                      for v, p in zip(g, ps)])

def train(adaptive, iters=3000, alpha=0.1, every=100, seed=0, log=False,
          cap=float('inf')):
    torch.manual_seed(seed)
    net = mlp(20, 2, torch.nn.Tanh)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    lam = 1.0
    for it in range(iters):
        L_r, L_b = terms(net)
        if adaptive and it % every == 0:
            gr, gb = grads(net, L_r), grads(net, L_b)
            lam_hat = (gr.abs().max()/gb.abs().mean()).item()
            lam = min((1 - alpha)*lam + alpha*lam_hat, cap)
            if log and it in (0, 1000, 2900):
                print(f"   iteration {it:4d}: lam_hat = {lam_hat:9.2f}, lam = {lam:8.2f}")
        loss = L_r + lam*L_b
        opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        bnd = net(xb).abs().max().item()
    return net, lam, bnd

if __name__ == "__main__":
    torch.manual_seed(0)
    net = mlp(20, 2, torch.nn.Tanh)                 # the initial network
    L_r, L_b = terms(net)
    gr, gb = grads(net, L_r), grads(net, L_b)
    print(f"at initialisation: L_r = {L_r.item():.3e}, L_b = {L_b.item():.3e}")
    print(f"  ||grad L_r|| = {gr.norm().item():.3e},  ||grad L_b|| = {gb.norm().item():.3e}")
    print(f"  max|grad L_r| = {gr.abs().max().item():.3e},  mean|grad L_b| = "
          f"{gb.abs().mean().item():.3e},  lam_hat = "
          f"{(gr.abs().max()/gb.abs().mean()).item():.2f}")
    print("fixed weight lam = 1:")
    net, lam, bnd = train(False)
    rel, mx = errors(net)
    print(f"   |u| at boundary = {bnd:.3e}, max error = {mx:.3e}")
    print("adaptive weight (alpha = 0.1, every 100 iterations):")
    net, lam, bnd = train(True, log=True)
    rel, mx = errors(net)
    print(f"   final lam = {lam:.2f}, |u| at boundary = {bnd:.3e}, max error = {mx:.3e}")
    print("adaptive weight capped at lam <= 100:")
    net, lam, bnd = train(True, cap=100.0)
    rel, mx = errors(net)
    print(f"   final lam = {lam:.2f}, |u| at boundary = {bnd:.3e}, max error = {mx:.3e}")
