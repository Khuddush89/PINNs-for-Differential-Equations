# Program 3.20: a nonlinear prototype -- the steady viscous Burgers equation
#     -nu u'' + u u' = 0  on (-1, 1),   u(-1) = c,  u(1) = -c,
# with c = tanh(1/(2 nu)); the exact solution u = -tanh(x/(2 nu)) has an
# interior layer of width O(nu) at x = 0.  The program also reports where
# the computed u changes sign (the computed layer centre x0) and the error
# that a pure shift of the exact layer to x0 would cause.  Hard trial solution
#     u = -c x + (1 - x^2) N(x);  Adam (lr 1e-3, 3000 its) then L-BFGS.
import math, pathlib, numpy as np, torch
torch.set_default_dtype(torch.float64); torch.set_num_threads(1)

def solve(nu, n_col=128, seed=0):
    torch.manual_seed(seed)
    net = torch.nn.Sequential(torch.nn.Linear(1, 30), torch.nn.Tanh(),
                              torch.nn.Linear(30, 30), torch.nn.Tanh(),
                              torch.nn.Linear(30, 1))
    c = math.tanh(1/(2*nu))
    u = lambda x: -c*x + (1 - x**2)*net(x)
    x = torch.linspace(-1, 1, n_col + 2)[1:-1].reshape(-1, 1).requires_grad_(True)
    def loss_fn():
        ux = u(x)
        du = torch.autograd.grad(ux.sum(), x, create_graph=True)[0]
        d2u = torch.autograd.grad(du.sum(), x, create_graph=True)[0]
        return torch.mean((-nu*d2u + ux*du)**2)        # nonlinear residual
    adam = torch.optim.Adam(net.parameters(), lr=1e-3)
    for _ in range(3000):
        adam.zero_grad(); L = loss_fn(); L.backward(); adam.step()
    L_adam = L.item()
    lbfgs = torch.optim.LBFGS(net.parameters(), max_iter=1000, history_size=50,
                              tolerance_grad=1e-12, tolerance_change=1e-15,
                              line_search_fn="strong_wolfe")
    def closure():
        lbfgs.zero_grad(); L = loss_fn(); L.backward(); return L
    lbfgs.step(closure)
    xt = torch.linspace(-1, 1, 2001).reshape(-1, 1)
    with torch.no_grad():
        ut, ue = u(xt), -torch.tanh(xt/(2*nu))
    return L_adam, loss_fn().item(), (ut - ue).abs().max().item(), xt, ut, ue

if __name__ == "__main__":
    print("   nu     loss (Adam)   loss (L-BFGS)   max error   layer centre"
          "   shift error")
    data = {}
    for nu in (0.2, 0.1, 0.05, 0.02):
        La, Lb, e, xt, ut, ue = solve(nu)
        xs, us = xt.numpy().ravel(), ut.numpy().ravel()
        i = np.where(np.diff(np.sign(us)) != 0)[0][0]   # sign change of u
        x0 = xs[i] - us[i]*(xs[i+1] - xs[i])/(us[i+1] - us[i])
        # max |tanh((x - x0)/(2 nu)) - tanh(x/(2 nu))| = 2 tanh(|x0|/(4 nu))
        shift = 2*math.tanh(abs(x0)/(4*nu))
        print(f"  {nu:4.2f}    {La:.3e}     {Lb:.3e}       {e:.3e}    {x0: .4f}"
              f"       {shift:.3e}")
        data[f"u_{nu}"] = ut.numpy().ravel()
    out = pathlib.Path(__file__).resolve().parents[2]/"numerical_results"/"chapter03"
    np.savez(out/"burgers_data.npz", x=xt.numpy().ravel(), **data)
