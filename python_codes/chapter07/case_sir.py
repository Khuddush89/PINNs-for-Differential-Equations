# Program 7.16: case study, epidemic parameters.  SIR model
#   S' = -beta S I,  I' = beta S I - gamma I,  S(0) = 0.99, I(0) = 0.01,
# beta = 0.5, gamma = 0.2 per day (R0 = 2.5).  Observed: I(t) every 2 days with
# Gaussian noise of standard deviation 0.005, (A) on days 0-60, (B) on days
# 0-14 only (early growth).  PINN (outputs S, I with the initial values built
# in, trainable log beta, log gamma) against least squares with solve_ivp.
import numpy as np, torch
from scipy.integrate import solve_ivp
from scipy.optimize import least_squares
from pinn_lib import mlp, train, d, Timer

b0, g0 = 0.5, 0.2
def I_model(t, b, g):
    s = solve_ivp(lambda _, y: [-b*y[0]*y[1], b*y[0]*y[1] - g*y[1]], (0, t[-1]), [0.99, 0.01],
                  t_eval=t, rtol=1e-10, atol=1e-12)
    return s.y[1]
print("data       method   beta      gamma     beta-gamma  R0       time (s)")
for name, Tend in (("(A) 0-60", 60), ("(B) 0-14", 14)):
    td = np.arange(0, Tend + 1, 2.0); Id = I_model(td, b0, g0) + 0.005*np.random.default_rng(0).standard_normal(td.size)
    with Timer() as tl:
        f = least_squares(lambda p: I_model(td, *p) - Id, [0.3, 0.1], bounds=([0.01, 0.01], [3, 3]))
    J = f.jac; s2 = np.sum(f.fun**2)/(td.size - 2); C = s2*np.linalg.inv(J.T @ J)
    se = np.sqrt(np.diag(C)); sed = np.sqrt(C[0, 0] + C[1, 1] - 2*C[0, 1])
    net = mlp(n_out=2, seed=0); lp = torch.tensor([np.log(0.3), np.log(0.1)], requires_grad=True)
    tc = torch.linspace(0, Tend, 200).reshape(-1, 1); Td = torch.tensor(td).reshape(-1, 1); Y = torch.tensor(Id).reshape(-1, 1)
    def SI(t):
        N = net(t/Tend); return 0.99 + t/Tend*N[:, :1], 0.01 + t/Tend*N[:, 1:]
    def loss():
        t = tc.clone().requires_grad_(True); S, I = SI(t); b, g = torch.exp(lp)
        r1 = d(S, t) + b*S*I; r2 = d(I, t) - b*S*I + g*I
        return torch.mean((SI(Td)[1] - Y)**2) + 100*torch.mean(r1**2 + r2**2)
    with Timer() as tp: train(list(net.parameters()) + [lp], loss, adam=3000, lbfgs=1500)
    bp, gp = torch.exp(lp).tolist()
    print(f"{name}   LS       {f.x[0]:.4f}    {f.x[1]:.4f}    {f.x[0] - f.x[1]:.4f}      {f.x[0]/f.x[1]:.3f}    {tl.s:5.2f}")
    print(f"           (s.e.)   {se[0]:.4f}    {se[1]:.4f}    {sed:.4f}")
    print(f"           PINN     {bp:.4f}    {gp:.4f}    {bp - gp:.4f}      {bp/gp:.3f}    {tp.s:5.1f}")
    if Tend == 60:
        tt = np.linspace(0, 60, 241)
        with torch.no_grad(): Ip = SI(torch.tensor(tt).reshape(-1, 1))[1].numpy().ravel()
        np.savez("../../numerical_results/chapter07/case_sir.npz", td=td, Id=Id, tt=tt, Ie=I_model(tt, b0, g0), Ip=Ip)
