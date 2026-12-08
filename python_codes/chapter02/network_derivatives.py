# Program 2.8: derivatives of a network with respect to its INPUT
# u(x) = v1 tanh(w1 x + b1) + v2 tanh(w2 x + b2) + c
import torch
torch.set_default_dtype(torch.float64)

w = torch.tensor([2.0, -1.0]); b = torch.tensor([0.0, 0.5])
v = torch.tensor([1.0, 3.0]);  c = 0.2
u = lambda x: (v*torch.tanh(w*x + b)).sum() + c

x = torch.tensor(0.5, requires_grad=True)
ux = torch.autograd.grad(u(x), x, create_graph=True)[0]
uxx = torch.autograd.grad(ux, x)[0]
s = torch.tanh(w*0.5 + b)                         # hand formulae
print(f"u(0.5)   = {u(x).item():.6f}")
print(f"u_x      = {ux.item():.6f}   formula {(v*w*(1 - s**2)).sum().item():.6f}")
print(f"u_xx     = {uxx.item():.6f}   formula "
      f"{(-2*v*w**2*s*(1 - s**2)).sum().item():.6f}")
