# Program 7.11: a hybrid inverse solver.  Identify the diffusivity kappa in
# u_t = kappa u_xx on (0, 1), u(0,t) = u(1,t) = 0, u(x,0) = sin(pi x) + 0.5 sin(3 pi x)
# (true kappa = 0.1) from 4 sensors x = 0.2, 0.4, 0.6, 0.8 read at t = 0.05, ..., 1
# (80 values, noise 0 or 0.01).  Hybrid: a Crank-Nicolson solver written in torch
# (h = 1/50, k = 1/100), differentiated by automatic differentiation, L-BFGS on
# log kappa.  PINN: u = u0(x) + t x(1 - x) N(x, t), trainable kappa, 1000 residual
# points.  Both start from kappa = 0.5.
import numpy as np, torch
from pinn_lib import mlp, train, d, Timer

pi, k0 = np.pi, 0.1
ue = lambda x, t, k: np.exp(-k*pi**2*t)*np.sin(pi*x) + 0.5*np.exp(-9*k*pi**2*t)*np.sin(3*pi*x)
xs, ts = np.array([0.2, 0.4, 0.6, 0.8]), np.linspace(0.05, 1, 20)
Xs, Ts = np.meshgrid(xs, ts)
def cn_forward(kappa, n=50, m=100):
    h, k = 1/n, 1/m; x = torch.linspace(0, 1, n + 1)[1:-1]
    A = (torch.diag(-2*torch.ones(n - 1)) + torch.diag(torch.ones(n - 2), 1) + torch.diag(torch.ones(n - 2), -1))/h**2
    I = torch.eye(n - 1); L, R = I - 0.5*k*kappa*A, I + 0.5*k*kappa*A
    u = torch.sin(pi*x) + 0.5*torch.sin(3*pi*x); out = []
    for j in range(1, m + 1):
        u = torch.linalg.solve(L, R @ u)
        if j % 5 == 0: out.append(u[[9, 19, 29, 39]])          # x = 0.2, ..., 0.8 at t = 0.05, ..., 1
    return torch.stack(out)
print("noise   method          kappa       rel. error   time (s)")
for lev in (0.0, 0.01):
    D = torch.tensor(ue(Xs, Ts, k0) + lev*np.random.default_rng(0).standard_normal(Xs.shape))
    lk = torch.tensor([np.log(0.5)], requires_grad=True)
    with Timer() as tm: train([lk], lambda: torch.mean((cn_forward(torch.exp(lk)) - D)**2), adam=0, lbfgs=100)
    kh = np.exp(lk.item()); print(f"{lev:4.2f}    hybrid CN      {kh:.6f}    {abs(kh - k0)/k0:.2e}     {tm.s:6.2f}")
    net = mlp(n_in=2, seed=0); lk2 = torch.tensor([np.log(0.5)], requires_grad=True)
    u = lambda x, t: torch.sin(pi*x) + 0.5*torch.sin(3*pi*x) + t*x*(1 - x)*net(torch.cat([x, t], 1))
    P = torch.tensor(np.random.default_rng(1).random((1000, 2)))
    Xd = torch.tensor(Xs.reshape(-1, 1)); Td = torch.tensor(Ts.reshape(-1, 1)); Dd = D.reshape(-1, 1)
    def loss():
        x = P[:, :1].clone().requires_grad_(True); t = P[:, 1:].clone().requires_grad_(True); U = u(x, t)
        r = d(U, t) - torch.exp(lk2)*d(d(U, x), x)
        return torch.mean((u(Xd, Td) - Dd)**2) + torch.mean(r**2)
    with Timer() as tm: train(list(net.parameters()) + [lk2], loss, adam=2000, lbfgs=1000)
    kp = np.exp(lk2.item()); print(f"        PINN           {kp:.6f}    {abs(kp - k0)/k0:.2e}     {tm.s:6.2f}")
for n, m in ((50, 100), (100, 200), (200, 400)):
    D0 = torch.tensor(ue(Xs, Ts, k0)); lk = torch.tensor([np.log(0.5)], requires_grad=True)
    def fwd(kappa):
        full = cn_forward(kappa, n, m) if (n, m) == (50, 100) else None
        if full is not None: return full
        h, k = 1/n, 1/m; x = torch.linspace(0, 1, n + 1)[1:-1]
        A = (torch.diag(-2*torch.ones(n - 1)) + torch.diag(torch.ones(n - 2), 1) + torch.diag(torch.ones(n - 2), -1))/h**2
        I = torch.eye(n - 1); L, R = I - 0.5*k*kappa*A, I + 0.5*k*kappa*A
        u = torch.sin(pi*x) + 0.5*torch.sin(3*pi*x); out = []; idx = [n//5 - 1, 2*n//5 - 1, 3*n//5 - 1, 4*n//5 - 1]
        for j in range(1, m + 1):
            u = torch.linalg.solve(L, R @ u)
            if j % (m//20) == 0: out.append(u[idx])
        return torch.stack(out)
    train([lk], lambda: torch.mean((fwd(torch.exp(lk)) - D0)**2), adam=0, lbfgs=100)
    print(f"noise-free data, CN grid h = 1/{n}, k = 1/{m}: kappa = {np.exp(lk.item()):.7f},"
          f" rel. error {abs(np.exp(lk.item()) - k0)/k0:.1e}")
