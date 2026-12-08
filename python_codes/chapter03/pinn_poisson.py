# Program 3.18: reference implementation of a PINN for the 1-D Poisson
# problem
#        -u''(x) = pi^2 sin(pi x),  0 < x < 1,   u(0) = 0,  u(1) = 1,
# whose exact solution is u(x) = x + sin(pi x).  The steps are those of
# Algorithm 3.1: build the trial solution, sample collocation points,
# form the residual by automatic differentiation, minimise the loss with
# Adam and then L-BFGS, and finally test on a fine grid.
import math, pathlib
import numpy as np
import torch

torch.set_default_dtype(torch.float64)   # double precision throughout
torch.set_num_threads(1)                 # reproducible run times/results
torch.manual_seed(0)                     # reproducible initialisation

# ---------------------------------------------------------------- problem
def f(x):                                # right-hand side
    return math.pi**2*torch.sin(math.pi*x)

def u_exact(x):                          # used only for testing
    return x + torch.sin(math.pi*x)

# ----------------------------------------------------------------- network
# N_theta : R -> R, two hidden layers of 20 tanh neurons (481 parameters)
net = torch.nn.Sequential(
    torch.nn.Linear(1, 20), torch.nn.Tanh(),
    torch.nn.Linear(20, 20), torch.nn.Tanh(),
    torch.nn.Linear(20, 1))

def u_trial(x):
    # hard constraints: g(x) = x satisfies both boundary conditions and
    # x(1 - x) vanishes at x = 0 and x = 1, so u_trial obeys them exactly
    return x + x*(1 - x)*net(x)

# ------------------------------------------------------ collocation points
n_col = 64
x_col = (torch.arange(1, n_col + 1)/(n_col + 1)).reshape(-1, 1)
x_col.requires_grad_(True)               # we differentiate with respect to x

def residual(x):
    """r(x) = -u''(x) - f(x), computed by automatic differentiation"""
    u = u_trial(x)
    du = torch.autograd.grad(u.sum(), x, create_graph=True)[0]
    d2u = torch.autograd.grad(du.sum(), x, create_graph=True)[0]
    return -d2u - f(x)

def loss_fn():
    return torch.mean(residual(x_col)**2)   # mean-square residual

# ------------------------------------------------- stage 1: Adam iterations
history = []
adam = torch.optim.Adam(net.parameters(), lr=1e-3)
for it in range(2000):
    adam.zero_grad()
    loss = loss_fn()
    loss.backward()                      # gradient with respect to theta
    adam.step()
    history.append(loss.item())
print(f"after 2000 Adam iterations:  loss = {history[-1]:.3e}")

# ------------------------------------------------ stage 2: L-BFGS refinement
lbfgs = torch.optim.LBFGS(net.parameters(), lr=1.0, max_iter=500,
                          tolerance_grad=1e-12, tolerance_change=1e-15,
                          history_size=50, line_search_fn="strong_wolfe")
def closure():                           # L-BFGS re-evaluates the loss
    lbfgs.zero_grad()
    loss = loss_fn()
    loss.backward()
    history.append(loss.item())
    return loss
lbfgs.step(closure)
print(f"after L-BFGS ({len(history) - 2000} evaluations): "
      f"loss = {history[-1]:.3e}")

# ------------------------------------------------------------------ testing
x_test = torch.linspace(0, 1, 1001).reshape(-1, 1).requires_grad_(True)
r_test = residual(x_test).detach()
with torch.no_grad():
    err = u_trial(x_test) - u_exact(x_test)
    rel = torch.linalg.norm(err)/torch.linalg.norm(u_exact(x_test))
print(f"relative L2 error = {rel.item():.3e},  max error = "
      f"{err.abs().max().item():.3e}")
print(f"rms residual on 1001 test points = "
      f"{torch.sqrt(torch.mean(r_test**2)).item():.3e}")
print("    x      u_theta(x)     u(x)         error")
with torch.no_grad():
    for s in (0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0):
        xs = torch.tensor([[s]])
        a, b = u_trial(xs).item(), u_exact(xs).item()
        print(f"  {s:4.2f}   {a:.8f}   {b:.8f}   {a - b: .2e}")

# data for the figures of Sec. 3.8
out = pathlib.Path(__file__).resolve().parents[2]/"numerical_results"/"chapter03"
np.savez(out/"pinn_poisson_data.npz",
         history=np.array(history), x=x_test.detach().numpy().ravel(),
         err=err.numpy().ravel(), res=r_test.numpy().ravel())
