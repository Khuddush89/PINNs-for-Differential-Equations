# Program 2.2: activation functions and their derivatives (autograd check)
import torch
torch.set_default_dtype(torch.float64)

acts = {
    "sigmoid":  (torch.sigmoid, lambda z: torch.sigmoid(z)*(1 - torch.sigmoid(z))),
    "tanh":     (torch.tanh,    lambda z: 1 - torch.tanh(z)**2),
    "ReLU":     (torch.relu,    lambda z: (z > 0).double()),
    "softplus": (torch.nn.functional.softplus, torch.sigmoid),
    "sin":      (torch.sin,     torch.cos),
    "SiLU":     (torch.nn.functional.silu,
                 lambda z: torch.sigmoid(z)*(1 + z*(1 - torch.sigmoid(z)))),
}
z = torch.tensor([-1.0, 0.5, 2.0], requires_grad=True)
print("name        sigma(z) at z = -1, 0.5, 2         max|autograd - formula|")
for name, (f, df) in acts.items():
    val = f(z)
    g = torch.autograd.grad(val.sum(), z)[0]
    err = (g - df(z.detach())).abs().max().item()
    print(f"{name:9s} {val.detach().numpy().round(6)!s:34s} {err:.1e}")
