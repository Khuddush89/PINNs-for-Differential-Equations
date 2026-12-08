# Program 5.x: identifying the viscosity in the Burgers equation from data.
# 1000 values of the Cole-Hopf solution of Program 5.10 (nu = 0.01/pi) at
# random points of [-1,1] x [0,1], exact or with 1% noise.  The PINN uses the
# residual u_t + u u_x - nu u_xx with nu = e^p trainable and the data, but no
# initial or boundary conditions (the setting of Raissi et al.).
import math, numpy as np, torch
from pde_pinn import mlp, sobol, D, lap, train
from fd_pde import burgers_exact

nu_true = 0.01/math.pi; rng = np.random.default_rng(0)
xd, td = -1 + 2*rng.random(1000), rng.random(1000)
ud = np.array([burgers_exact(np.array([x]), t, nu_true)[0] for x, t in zip(xd, td)])
noise = rng.standard_normal(1000)
X = sobol(4096, [-1, 0], [1, 1]); Xd = torch.tensor(np.stack([xd, td], 1))
print(f"true nu = {nu_true:.6e}")
print(" noise   estimate of nu   relative error   final loss")
for level in (0.0, 0.01):
    Ud = torch.tensor(ud + level*np.std(ud)*noise).reshape(-1, 1)
    net = mlp(width=32, depth=4, seed=0); p = torch.tensor([math.log(0.05)], requires_grad=True)
    def loss():
        U = net(X); r = D(U, X, 1) + U*D(U, X, 0) - torch.exp(p)*lap(U, X, dims=[0])
        return torch.mean(r**2) + torch.mean((net(Xd) - Ud)**2)
    h = train(list(net.parameters()) + [p], loss, adam=3000, lbfgs=2000)
    nu = math.exp(p.item())
    print(f" {level:4.2f}    {nu:.6e}     {abs(nu - nu_true)/nu_true:.3e}      {h[-1]:.3e}")
