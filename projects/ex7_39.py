"""Exercise 7.39. Synthetic data only. The first 21 days include day zero."""
from pathlib import Path
import sys
import numpy as np
import torch
from scipy.integrate import solve_ivp
from scipy.optimize import least_squares
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"python_codes/chapter07"))
from pinn_lib import mlp, d, train

days = np.arange(0.,21.,2.)
def solution(p):
    b,g = p
    sol = solve_ivp(lambda t,y: [-b*y[0]*y[1],b*y[0]*y[1]-g*y[1]],
                    (0.,20.),[.99,.01],t_eval=days,rtol=1e-10,atol=1e-12)
    if not sol.success:
        raise ValueError(sol.message)
    return sol.y[1]

def fit(seed,obs,weights):
    net = mlp(n_out=2, seed=seed)
    lp = torch.tensor(np.log([.3,.1]),requires_grad=True)
    tc = torch.linspace(0,20,200)[:,None]
    td, target, w = [torch.tensor(v)[:,None] for v in (days,obs,weights)]
    def state(t):
        out = net(t/20)
        return .99+t/20*out[:,:1], .01+t/20*out[:,1:]
    def loss():
        t = tc.clone().requires_grad_(True)
        s,i = state(t)
        b,g = torch.exp(lp)
        r1 = d(s,t)+b*s*i
        r2 = d(i,t)-b*s*i+g*i
        return (w*(state(td)[1]-target)**2).mean()+100*(r1**2+r2**2).mean()
    train(list(net.parameters())+[lp], loss, adam=3000, lbfgs=1500)
    b,g = torch.exp(lp).tolist()
    print("PINN",seed,b,g,b/g,"objective",loss().item())

if __name__ == "__main__":
    truth = solution([.5,.2])
    sigma = .1*truth
    obs = truth+sigma*np.random.default_rng(0).standard_normal(days.size)
    # Known synthetic noise scales. No estimated residual variance multiplier.
    res = least_squares(lambda p: (solution(p)-obs)/sigma,[.3,.1],
                        bounds=([.01,.01],[3.,3.]))
    if not res.success:
        raise ValueError(res.message)
    b,g = res.x
    cov = np.linalg.inv(res.jac.T@res.jac)
    v = np.array([1/g,-b/g**2])
    print("WLS beta gamma R0",b,g,b/g)
    print("standard errors",*np.sqrt(cov.diagonal()),np.sqrt(v@cov@v))
    print("covariance",cov)
    w = sigma**-2
    for seed in (0,1,2):
        fit(seed,obs,w/w.mean())
