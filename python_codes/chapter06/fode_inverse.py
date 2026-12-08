# Program 6.5: identifying the order a of D^a u = -u, u(0) = 1, from 25 samples
# of u = E_a(-t^a) with a = 0.6 (noise-free and 1% noise).  L1-fPINN on a
# uniform grid (N = 100) with a trainable order, against least-squares
# fitting of the exact Mittag-Leffler solution.
import math, numpy as np, torch
from scipy.optimize import minimize_scalar
from frac_lib import ml, mlp, train

a_true, N = 0.6, 100
tg = torch.linspace(0, 1, N + 1).reshape(-1, 1); idx = np.arange(4, N + 1, 4)
clean = ml(a_true, -tg.numpy().ravel()[idx]**a_true)
m = torch.arange(N, dtype=torch.float64)
J, K = torch.meshgrid(torch.arange(N), torch.arange(N), indexing="ij")
print(" noise   PINN estimate   rel. error   |   least-squares fit   rel. error")
for noise in (0.0, 0.01):
    rng = np.random.default_rng(0); data = clean*(1 + noise*rng.standard_normal(len(idx)))
    D = torch.tensor(data).reshape(-1, 1)
    net = mlp(seed=0); p = torch.zeros(1, requires_grad=True)      # a = 0.5 + 0.5 tanh(p) in (0, 1)
    u = lambda t: 1 + t*net(t)
    def loss():
        a = 0.5 + 0.5*torch.tanh(p); b = (m + 1)**(1 - a) - m**(1 - a)
        B = torch.where(K <= J, b[(J - K).clamp(min=0)], torch.zeros(()))
        U = u(tg); dU = U[1:] - U[:-1]
        Dc = N**a/torch.exp(torch.lgamma(2 - a))*(B @ dU)
        return torch.mean((Dc + U[1:])**2) + 10*torch.mean((U[idx] - D)**2)
    train(list(net.parameters()) + [p], loss, adam=3000, lr=2e-3, lbfgs=1000)
    ap = (0.5 + 0.5*torch.tanh(p)).item()
    fit = minimize_scalar(lambda a: np.sum((ml(a, -tg.numpy().ravel()[idx]**a) - data)**2),
                          bounds=(0.2, 0.99), method="bounded", options={"xatol": 1e-8}).x
    print(f" {noise:.2f}      {ap:.6f}      {abs(ap - a_true)/a_true:.2e}   |       {fit:.6f}       {abs(fit - a_true)/a_true:.2e}")
