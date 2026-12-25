"""Exercise 6.31. First separation on a fixed grid for the delay problem."""
from pathlib import Path
import sys
import numpy as np
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"python_codes/chapter06"))
from dde_lib import rk4_dde
from frac_lib import mlp, d, train

def reference(h):
    return rk4_dde(lambda t,y,z: 0.2*z/(1+z**10)-0.1*y,
                   lambda t: np.full_like(t,1.2),17.,200.,h)[:2]

def fit(seed,t):
    start, prev = 1.2, None
    predictions = np.empty_like(t)
    for left in range(0,200,17):
        right = min(left+17,200)
        net = mlp(width=16,depth=2,seed=seed+left)
        # Scale local time by the delay. Bind this window's data by value.
        def u(x,net=net,start=start):
            return start+x*net(x)
        nodes = torch.linspace(0,(right-left)/17,129).reshape(-1,1)
        with torch.no_grad():
            lag = torch.full_like(nodes,1.2) if prev is None else prev(nodes)
            forcing = 0.2*lag/(1+lag**10)
        def loss():
            x = nodes.clone().requires_grad_(True)
            y = u(x)
            return ((d(y,x)+17*(0.1*y-forcing))**2).mean()
        train(net.parameters(),loss,adam=300,lbfgs=180)
        mask = (t>=left)&(t<=right)
        with torch.no_grad():
            predictions[mask] = u(torch.tensor((t[mask]-left)/17)[:,None]).numpy().ravel()
            start = u(nodes[-1:]).item()
        prev = u
    return predictions

if __name__ == "__main__":
    _, coarse = reference(0.05)
    t, fine = reference(0.025)
    gap = np.max(abs(coarse-fine[::2]))
    print("RK4 refinement gap",gap)
    if gap>0.005:
        raise ValueError("Refine RK4 before using this reference.")
    for seed in (0,1,2):
        error = abs(fit(seed,t)-fine)
        if not np.isfinite(error).all():
            raise ValueError("Nonfinite trajectory.")
        hits = np.flatnonzero(error>0.05)
        print("seed",seed,"maximum",error.max(),"first crossing",t[hits[0]] if len(hits) else "none")
