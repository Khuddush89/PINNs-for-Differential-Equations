# Program 3.1: residual of a hard-constrained trial solution for
#   u' = -u, u(0) = 1,  trial u(t) = 1 + t N(t),  N(t) = v tanh(w t + b) + c,
# computed by hand formulae and by automatic differentiation at t = 0.5
import torch
torch.set_default_dtype(torch.float64)

w = torch.tensor(1.0); b = torch.tensor(0.0)
v = torch.tensor(-0.5, requires_grad=True); c = torch.tensor(-0.5)
N = lambda t: v*torch.tanh(w*t + b) + c
u = lambda t: 1 + t*N(t)                          # u(0) = 1 for every v, w, b, c

t = torch.tensor(0.5, requires_grad=True)
ut = u(t)
du = torch.autograd.grad(ut, t, create_graph=True)[0]   # u'(t) by autograd
r = du + ut                                       # residual of u' + u = 0
r2 = r**2
r2.backward()                                     # d(r^2)/dv

s = torch.tanh(w*0.5 + b)                         # hand formulae
N_h = v.item()*s + c; dN_h = v.item()*w*(1 - s**2)
u_h = 1 + 0.5*N_h; du_h = N_h + 0.5*dN_h
print(f"N(0.5) = {N_h:.6f},  N'(0.5) = {dN_h:.6f}")
print(f"u(0.5):  autograd {ut.item():.6f}   hand {u_h:.6f}   exact {torch.exp(-t).item():.6f}")
print(f"u'(0.5): autograd {du.item():.6f}   hand {du_h:.6f}")
print(f"residual r(0.5) = {r.item():.6f},  d(r^2)/dv = {v.grad.item():.6f}")
