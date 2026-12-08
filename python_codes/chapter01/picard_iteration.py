# Program 1.1: Picard iterates for y' = x + y, y(0) = 1
import sympy as sp

x, s = sp.symbols('x s')
f = lambda x, y: x + y          # right-hand side f(x, y)
y = sp.Integer(1)               # phi_0(x) = y0 = 1
exact = 2*sp.exp(x) - x - 1

for k in range(1, 5):
    # phi_k(x) = y0 + int_0^x f(s, phi_{k-1}(s)) ds
    y = 1 + sp.integrate(f(s, y.subs(x, s)), (s, 0, x))
    y = sp.expand(y)
    err = abs(float(y.subs(x, 0.5) - exact.subs(x, 0.5)))
    print(f"phi_{k}(x) = {y}")
    print(f"   phi_{k}(0.5) = {float(y.subs(x, 0.5)):.8f},"
          f"  error = {err:.2e}")
print(f"exact y(0.5) = {float(exact.subs(x, 0.5)):.8f}")
