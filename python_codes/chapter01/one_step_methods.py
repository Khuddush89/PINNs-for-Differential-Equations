# Program 1.2: Euler, Heun (RK2) and classical RK4 methods
import numpy as np

def euler_step(f, x, y, h):
    return y + h*f(x, y)

def heun_step(f, x, y, h):
    k1 = f(x, y)
    k2 = f(x + h, y + h*k1)
    return y + 0.5*h*(k1 + k2)

def rk4_step(f, x, y, h):
    k1 = f(x, y)
    k2 = f(x + h/2, y + h/2*k1)
    k3 = f(x + h/2, y + h/2*k2)
    k4 = f(x + h, y + h*k3)
    return y + h/6*(k1 + 2*k2 + 2*k3 + k4)

def solve(step, f, x0, y0, h, N):
    xs, ys = [x0], [np.asarray(y0, dtype=float)]
    for n in range(N):
        ys.append(step(f, xs[-1], ys[-1], h))
        xs.append(x0 + (n + 1)*h)
    return np.array(xs), np.array(ys)

if __name__ == "__main__":
    f = lambda x, y: x + y
    exact = lambda x: 2*np.exp(x) - x - 1
    h, N = 0.1, 5
    _, ye = solve(euler_step, f, 0.0, 1.0, h, N)
    _, yh = solve(heun_step, f, 0.0, 1.0, h, N)
    xs, yr = solve(rk4_step, f, 0.0, 1.0, h, N)
    print(" x     Euler       Heun        RK4         Exact")
    for i, x in enumerate(xs):
        print(f"{x:.1f}  {ye[i]:.8f}  {yh[i]:.8f}  {yr[i]:.8f}"
              f"  {exact(x):.8f}")
