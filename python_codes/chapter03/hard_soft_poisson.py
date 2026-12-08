# Program 3.12: hard versus soft boundary conditions for the PINN of
# -u'' = pi^2 sin(pi x), u(0) = u(1) = 0, and the effect of the
# boundary weight lam in the soft loss  L_r + lam * L_b.
from poisson1d import train_poisson, errors
import torch

def boundary_error(u):
    with torch.no_grad():
        return max(abs(u(torch.tensor([[0.0]])).item()),
                   abs(u(torch.tensor([[1.0]])).item()))

if __name__ == "__main__":
    print("variant          final loss   |u| at boundary   rel. L2 error   max error")
    runs = [("hard", True, 0.0)] + [(f"soft lam={l:g}", False, l)
                                    for l in (0.01, 1.0, 100.0, 1e4)]
    for name, hard, lam in runs:
        u, hist = train_poisson(hard=hard, lam_b=lam)
        rel, mx = errors(u)
        print(f"{name:15s}  {hist[-1]:.3e}    {boundary_error(u):.3e}        "
              f"{rel:.3e}       {mx:.3e}")
