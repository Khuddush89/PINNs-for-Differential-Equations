# Program 6.7: a space-fractional boundary value problem -D^b u = f on (0, 1),
# u(0) = u(1) = 0, with the left Riemann-Liouville derivative of order b = 1.5
# and exact solution u = x^2 - x^3.
#  FD: shifted Grunwald-Letnikov formula (first order);
#  PINN (a): network values on the grid with the same formula (M = 64);
#  PINN (b): mesh-free, D^b u = (d/dx)^2 I^{2-b} u, with
#     I^{2-b} u(x) = x^{2-b}/Gamma(2-b) int_0^1 (1-s)^{1-b} u(x s) ds  (Gauss-Jacobi),
#     differentiated twice by automatic differentiation.
import math, numpy as np, torch
from frac_lib import gl_weights, jacobi01, mlp, train, d

b = 1.5; G = math.gamma
ue = lambda x: x**2 - x**3
f = lambda x: -(2/G(3 - b)*x**(2 - b) - 6/G(4 - b)*x**(3 - b))
def gl_matrix(M):
    h = 1/M; g = gl_weights(b, M + 1); A = np.zeros((M - 1, M - 1))
    for i in range(1, M):                       # D^b u(x_i) ~ h^-b sum_k g_k u_{i-k+1}
        for k in range(0, i + 2):
            j = i - k + 1
            if 1 <= j <= M - 1: A[i - 1, j - 1] += g[k]/h**b
    return A
print("shifted Grunwald-Letnikov FD:   M     max error   order")
prev = None
for M in (16, 32, 64, 128, 256):
    x = np.linspace(0, 1, M + 1)[1:-1]; U = np.linalg.solve(-gl_matrix(M), f(x))
    e = np.abs(U - ue(x)).max(); o = "" if prev is None else f"{math.log2(prev/e):.2f}"
    print(f"                              {M:4d}    {e:.3e}   {o}"); prev = e
xt = torch.linspace(0, 1, 201).reshape(-1, 1)
M = 64; x = torch.linspace(0, 1, M + 1)[1:-1].reshape(-1, 1); A = torch.tensor(gl_matrix(M))
net = mlp(seed=0); u = lambda x: x*(1 - x)*net(x)
h = train(net.parameters(), lambda: torch.mean((-A @ u(x) - f(x))**2))
with torch.no_grad(): E = (u(xt) - ue(xt)).abs().max().item()
print(f"PINN (a), GL on the grid M = 64: final loss {h[-1]:.3e}, max error {E:.3e}")
sq, wq = jacobi01(20, 1 - b, 0.0); sq, wq = torch.tensor(sq), torch.tensor(wq)
xc = torch.linspace(0, 1, 66)[1:-1].reshape(-1, 1)
net = mlp(seed=0); u = lambda x: x*(1 - x)*net(x)
def loss():
    X = xc.clone().requires_grad_(True)
    I = X**(2 - b)/G(2 - b)*(u((X*sq).reshape(-1, 1)).reshape(-1, len(sq)) @ wq).reshape(-1, 1)
    return torch.mean((-d(d(I, X), X) - f(X))**2)
h = train(net.parameters(), loss)
with torch.no_grad(): E = (u(xt) - ue(xt)).abs().max().item()
print(f"PINN (b), mesh-free Gauss-Jacobi: final loss {h[-1]:.3e}, max error {E:.3e}")
