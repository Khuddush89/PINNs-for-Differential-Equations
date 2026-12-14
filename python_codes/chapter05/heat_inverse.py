# Program 5.8: an inverse heat-conduction problem.  The diffusivity kappa
# in u_t = kappa u_xx on [0,1] x [0,1] is unknown (true value 0.2); the
# solution is u = e^{-kappa pi^2 t} sin(pi x) + 0.5 e^{-4 kappa pi^2 t} sin(2 pi x).
# Data: 60 point values (Sobol points), exact or with 1% noise.  The PINN
# uses only the PDE and the data, with no initial or boundary conditions.  A
# classical alternative (which needs the initial and boundary data) fits
# kappa by minimising the data misfit of a Crank-Nicolson solution.
import math, numpy as np, torch
from scipy.optimize import minimize_scalar
from pde_pinn import mlp, sobol, D, lap, train
from fd_pde import heat

pi, kap = math.pi, 0.2
exact = lambda x, t, m=np: m.exp(-kap*pi**2*t)*m.sin(pi*x) + 0.5*m.exp(-4*kap*pi**2*t)*m.sin(2*pi*x)
X = sobol(2048, [0, 0], [1, 1])
Xd = sobol(60, [0, 0], [1, 1], seed=7).detach()
ud0 = exact(Xd[:, :1], Xd[:, 1:], torch); rng = np.random.default_rng(0)
noise = torch.tensor(rng.standard_normal((60, 1)))
print(" noise   estimate of kappa   relative error   final loss")
for level in (0.0, 0.01):
    ud = ud0*(1 + level*noise)
    net = mlp(width=32, depth=3, seed=0); p = torch.zeros(1, requires_grad=True)   # kappa = e^p
    def loss():
        U = net(X); r = D(U, X, 1) - torch.exp(p)*lap(U, X, dims=[0])
        return torch.mean(r**2) + torch.mean((net(Xd) - ud)**2)
    h = train(list(net.parameters()) + [p], loss, adam=3000, lbfgs=1000)
    k = math.exp(p.item())
    print(f" {level:4.2f}      {k:.6f}          {abs(k - kap)/kap:.2e}       {h[-1]:.3e}")
# classical: least-squares fit of kappa with a Crank-Nicolson forward solver
xd, td = Xd[:, 0].numpy(), Xd[:, 1].numpy(); u0 = lambda x: np.sin(pi*x) + 0.5*np.sin(2*pi*x)
def misfit(k, ud):
    pred = np.empty(60)
    for i in range(60):
        x, U = heat(u0, k, td[i], 100, max(1, int(math.ceil(100*td[i]))), 0.5)
        pred[i] = np.interp(xd[i], x, U)
    return np.mean((pred - ud)**2)
for level in (0.0, 0.01):
    ud = (ud0*(1 + level*noise)).numpy().ravel()
    r = minimize_scalar(lambda k: misfit(k, ud), bounds=(0.05, 1.0), method="bounded",
                        options={"xatol": 1e-8})
    print(f" CN fit (h = k = 0.01), noise {level:4.2f}: kappa = {r.x:.6f}, {r.nfev} forward solves")
