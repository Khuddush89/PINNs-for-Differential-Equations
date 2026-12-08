# Program 7.3: identifiability.
# (a) Structural: y' = -a b y, y(0) = 1, data from a b = 2.  Only the product
#     is identifiable; PINNs started from five random (a, b) return five
#     different pairs with the same product.
# (b) Practical: y'' + p y' + q y = 0, y(0) = 1, y'(0) = -1.2, i.e.
#     y = A e^{-k1 t} + B e^{-k2 t} with rates k1 = 1, k2 = 1.5 (p = 2.5,
#     q = 1.5), 30 samples on [0, 4], 1 % noise.  p and q are identifiable in
#     principle but badly determined; we compare PINN, least squares and the
#     condition number of the sensitivity matrix.
import numpy as np, torch
from scipy.optimize import least_squares
from pinn_lib import mlp, train, d

td = np.linspace(0, 2, 20); Td = torch.tensor(td).reshape(-1, 1)
Yd = torch.tensor(np.exp(-2*td)).reshape(-1, 1); tc = torch.linspace(0, 2, 100).reshape(-1, 1)
print("(a) y' = -a b y:  seed   a          b          a b")
for seed in range(5):
    net = mlp(seed=seed); g = torch.Generator().manual_seed(seed)
    p = (torch.rand(2, generator=g)*2).log().requires_grad_(True)       # a, b = e^p, start in (0, 2)
    def loss():
        t = tc.clone().requires_grad_(True); U = net(t)
        return torch.mean((net(Td) - Yd)**2) + torch.mean((d(U, t) + torch.exp(p).prod()*U)**2)
    train(list(net.parameters()) + [p], loss, adam=1500, lbfgs=500)
    a, b = torch.exp(p).tolist()
    print(f"                    {seed}    {a:.6f}   {b:.6f}   {a*b:.6f}")

def yb(t, p, q):
    s = np.sqrt(p*p/4 - q); k1, k2 = p/2 - s, p/2 + s        # rates; y(0) = 1, y'(0) = -1.2
    B = (-1.2 + k1)/(k1 - k2); return (1 - B)*np.exp(-k1*t) + B*np.exp(-k2*t)
tb = np.linspace(0, 4, 30); rng = np.random.default_rng(0)
ybd = yb(tb, 2.5, 1.5) + 0.01*rng.standard_normal(tb.size)
f = least_squares(lambda x: yb(tb, *x) - ybd, [3.0, 2.0], bounds=([0.5, 0.1], [6, 8.9]))
J = f.jac; sv = np.linalg.svd(J, compute_uv=False)
s2 = np.sum(f.fun**2)/(tb.size - 2); se = np.sqrt(np.diag(s2*np.linalg.inv(J.T @ J)))
print(f"(b) least squares: p = {f.x[0]:.4f} (+-{se[0]:.3f}), q = {f.x[1]:.4f} (+-{se[1]:.3f});"
      f" true p = 2.5, q = 1.5")
print(f"    data misfit (rms): LS {np.sqrt(np.mean(f.fun**2)):.2e}, true parameters"
      f" {np.sqrt(np.mean((yb(tb, 2.5, 1.5) - ybd)**2)):.2e}")
k = lambda p, q: (p/2 - np.sqrt(p*p/4 - q), p/2 + np.sqrt(p*p/4 - q))
print(f"    rates from LS: {k(*f.x)[0]:.4f}, {k(*f.x)[1]:.4f}; singular values of J: {sv[0]:.3e}, {sv[1]:.3e},"
      f" ratio {sv[0]/sv[1]:.0f}")
Tb, Yb = torch.tensor(tb).reshape(-1, 1), torch.tensor(ybd).reshape(-1, 1)
tcb = torch.linspace(0, 4, 200).reshape(-1, 1)
for seed in range(3):
    net = mlp(seed=seed); pq = torch.tensor([np.log(3.0), np.log(2.0)], requires_grad=True)
    u = lambda t: 1 - 1.2*t + t*t*net(t/4)                     # both initial conditions built in
    def loss():
        t = tcb.clone().requires_grad_(True); U = u(t); Ut = d(U, t)
        r = d(Ut, t) + torch.exp(pq[0])*Ut + torch.exp(pq[1])*U
        return torch.mean((u(Tb) - Yb)**2) + torch.mean(r**2)
    train(list(net.parameters()) + [pq], loss, adam=2000, lbfgs=1000)
    with torch.no_grad(): fit = torch.sqrt(torch.mean((u(Tb) - Yb)**2)).item()
    pp, qq = torch.exp(pq).tolist()
    print(f"    PINN seed {seed}: p = {pp:.4f}, q = {qq:.4f}, rates {k(pp, qq)[0]:.4f}, {k(pp, qq)[1]:.4f},"
          f" data misfit (rms) {fit:.2e}")
P, Q = np.meshgrid(np.linspace(1.8, 3.4, 81), np.linspace(0.6, 2.6, 81))
S = np.array([[np.sum((yb(tb, pp, qq) - ybd)**2) if pp*pp/4 > qq else np.nan for pp, qq in zip(pr, qr)]
              for pr, qr in zip(P, Q)])
np.savez("../../numerical_results/chapter07/inv_identifiability.npz", P=P, Q=Q, S=S, ls=f.x)
