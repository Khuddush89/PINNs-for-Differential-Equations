# Program 1.6: nonlinear shooting for y'' = 1.5 y^2, y(0) = 4, y(1) = 1
import numpy as np

def F(u):                      # u = (y, y')
    return np.array([u[1], 1.5*u[0]**2])

def y_at_1(s, N=20):
    """Integrate the IVP with slope s by RK4; return y(1)."""
    h, u = 1.0/N, np.array([4.0, s])
    for _ in range(N):
        k1 = F(u); k2 = F(u + h/2*k1)
        k3 = F(u + h/2*k2); k4 = F(u + h*k3)
        u = u + h/6*(k1 + 2*k2 + 2*k3 + k4)
    return u[0]

s0, s1 = -6.0, -10.0
g0, g1 = y_at_1(s0) - 1, y_at_1(s1) - 1
print(f"k=0  s = {s0:.10f}  y(1) = {g0 + 1:.10f}")
print(f"k=1  s = {s1:.10f}  y(1) = {g1 + 1:.10f}")
k = 1
while abs(g1) > 1e-10:
    s0, s1 = s1, s1 - g1*(s1 - s0)/(g1 - g0)   # secant update
    g0, g1 = g1, y_at_1(s1) - 1
    k += 1
    print(f"k={k}  s = {s1:.10f}  y(1) = {g1 + 1:.10f}")
