# Program 3.10: trial functions that satisfy boundary/initial conditions
# exactly, whatever the network N:  u = g + phi * N  with phi = 0 on the
# boundary (distance-like function), checked on random networks.
import math, torch
torch.set_default_dtype(torch.float64); torch.manual_seed(0)
net = torch.nn.Sequential(torch.nn.Linear(2, 16), torch.nn.Tanh(), torch.nn.Linear(16, 1))
net1 = torch.nn.Sequential(torch.nn.Linear(1, 16), torch.nn.Tanh(), torch.nn.Linear(16, 1))

# (a) unit disc, u = x^2 on the circle: g = x^2, phi = 1 - x^2 - y^2
th = torch.linspace(0, 2*math.pi, 1000).reshape(-1, 1)
X = torch.cat([torch.cos(th), torch.sin(th)], 1)
u = lambda X: X[:, :1]**2 + (1 - (X**2).sum(1, keepdim=True))*net(X)
print(f"disc:      max |u - g| on boundary = {(u(X) - X[:, :1]**2).abs().max().item():.1e}")

# (b) unit square, u = 0 on the boundary: phi = x(1-x)y(1-y)
s = torch.rand(1000, 1)
B = torch.cat([torch.cat([s, 0*s], 1), torch.cat([s, 0*s + 1], 1),
               torch.cat([0*s, s], 1), torch.cat([0*s + 1, s], 1)])
v = lambda X: (X[:, :1]*(1 - X[:, :1])*X[:, 1:]*(1 - X[:, 1:]))*net(X)
print(f"square:    max |u| on boundary     = {v(B).abs().max().item():.1e}")

# (c) second-order IVP u(0) = 2, u'(0) = -1: u = 2 - t + t^2 N(t)
t = torch.zeros(1, 1, requires_grad=True)
w = 2 - t + t**2*net1(t)
dw = torch.autograd.grad(w.sum(), t)[0]
print(f"IVP:       u(0) = {w.item():.6f},  u'(0) = {dw.item():.6f}")

# (d) mixed BVP u(0) = 1, u'(1) = 0:  u = 1 + x N(x) - (x^2/2)(N(1) + N'(1)),
#     since d/dx [x N] = N + x N' equals N(1) + N'(1) at x = 1
def U(x):
    one = torch.ones(1, 1, requires_grad=True)
    N1 = net1(one)
    dN1 = torch.autograd.grad(N1.sum(), one, create_graph=True)[0]
    return 1 + x*net1(x) - x**2/2*(N1 + dN1)
xx = torch.tensor([[0.0], [1.0]], requires_grad=True)
Ux = U(xx); dUx = torch.autograd.grad(Ux.sum(), xx)[0]
print(f"mixed BVP: u(0) = {Ux[0].item():.6f},  u'(1) = {dUx[1].item():.1e}")
