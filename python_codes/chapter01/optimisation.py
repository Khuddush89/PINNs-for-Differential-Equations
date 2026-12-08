# Program 1.9: gradient descent and Newton's method
import numpy as np

# (a) gradient descent on f(x, y) = x^2 + 5 y^2 with eta = 0.15
p, eta = np.array([2.0, 1.0]), 0.15
for k in range(6):
    p = p - eta*np.array([2*p[0], 10*p[1]])
print("GD after 6 steps:", np.round(p, 6))

# (b) Newton's method on the Rosenbrock function
f = lambda p: (1 - p[0])**2 + 100*(p[1] - p[0]**2)**2
def grad(p):
    x, y = p
    return np.array([-2*(1 - x) - 400*x*(y - x**2), 200*(y - x**2)])
def hess(p):
    x, y = p
    return np.array([[2 - 400*(y - 3*x**2), -400*x],
                     [-400*x, 200.0]])
p = np.array([-1.2, 1.0])
for k in range(7):
    print(f"k={k}  x=({p[0]: .6f},{p[1]: .6f})  f={f(p):.4e}")
    p = p - np.linalg.solve(hess(p), grad(p))
