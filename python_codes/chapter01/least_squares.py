# Program 1.8: discrete and continuous least-squares approximation
import numpy as np
from scipy.integrate import quad

# (a) straight-line fit by the normal equations
x = np.array([0.0, 1.0, 2.0, 3.0, 4.0])
y = np.array([1.0, 2.9, 5.1, 7.2, 8.8])
A = np.column_stack([np.ones_like(x), x])
c = np.linalg.solve(A.T @ A, A.T @ y)
print(f"line: y = {c[0]:.4f} + {c[1]:.4f} x,"
      f"  SSE = {np.sum((y - A @ c)**2):.4f}")

# (b) best L2 quadratic for e^x on [-1, 1] via Legendre polynomials
P = [lambda t: 1.0, lambda t: t, lambda t: 1.5*t**2 - 0.5]
coef = [(2*k + 1)/2*quad(lambda t: np.exp(t)*P[k](t), -1, 1)[0]
        for k in range(3)]
print("Legendre coefficients:", np.round(coef, 6))
q = lambda t: sum(ck*Pk(t) for ck, Pk in zip(coef, P))
t = np.linspace(-1, 1, 20001)
print(f"max |e^x - q(x)| = {np.max(np.abs(np.exp(t) - q(t))):.5f}")
print(f"max |e^x - Taylor| = "
      f"{np.max(np.abs(np.exp(t) - (1 + t + t**2/2))):.5f}")
