# Program 1.7: explicit FTCS scheme for u_t = u_xx on 0 < x < 1
import numpy as np

def ftcs(u0, h, k, T):
    x = np.linspace(0, 1, int(round(1/h)) + 1); r = k/h**2
    u = u0(x)
    for _ in range(int(round(T/k))):
        u[1:-1] = r*u[:-2] + (1 - 2*r)*u[1:-1] + r*u[2:]
    return x, u, r

def exact_hat(x, t, terms=400):       # Fourier series solution
    n = np.arange(1, terms + 1)[:, None]
    b = 8/(n*np.pi)**2*np.sin(n*np.pi/2)
    return np.sum(b*np.sin(n*np.pi*x)*np.exp(-(n*np.pi)**2*t), axis=0)

if __name__ == "__main__":
    # (a) two steps for u(x,0) = sin(pi x), h = 0.25, k = 0.025
    x, u, r = ftcs(lambda x: np.sin(np.pi*x), 0.25, 0.025, 0.05)
    print(f"r = {r:.2f}, u(x, 0.05) =", np.round(u, 6))
    print("exact          =",
          np.round(np.exp(-np.pi**2*0.05)*np.sin(np.pi*x), 6))
    # (b) hat initial data, h = 0.1: stable (r = 0.4), unstable (r = 0.6)
    hat = lambda x: 1 - np.abs(2*x - 1)
    for k in [0.004, 0.006]:
        x, u, r = ftcs(hat, 0.1, k, 0.12)
        err = np.max(np.abs(u - exact_hat(x, 0.12)))
        print(f"r = {r:.1f}: max|u - u_exact| at t = 0.12 is {err:.4e}")
