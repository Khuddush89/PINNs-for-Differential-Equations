# Program 2.3: a one-hidden-layer ReLU network that interpolates f
# at N + 1 equally spaced knots (constructive universal approximation)
import numpy as np

def relu_interpolant(f, a, b, N):
    t = np.linspace(a, b, N + 1)                  # knots
    s = np.diff(f(t))/np.diff(t)                  # slopes on subintervals
    c = np.r_[s[0], np.diff(s)]                   # output weights
    # N(x) = f(a) + sum_k c_k ReLU(x - t_k), k = 0, ..., N-1
    return lambda x: f(a) + np.maximum(0, x[:, None] - t[:-1]) @ c, c

if __name__ == "__main__":
    net, c = relu_interpolant(lambda x: x**2, 0.0, 1.0, 4)
    print("weights for x^2 on [0,1], N = 4:", c)
    xx = np.linspace(0, 1, 100001)
    print(f"max error = {np.max(np.abs(net(xx) - xx**2)):.6f}  (h^2/4 = {0.25**2/4})")
    print("   N   hidden units   max error for sin x on [0, pi]   ratio")
    prev = None
    xx = np.linspace(0, np.pi, 200001)
    for N in [4, 8, 16, 32, 64]:
        net, _ = relu_interpolant(np.sin, 0.0, np.pi, N)
        err = np.max(np.abs(net(xx) - np.sin(xx)))
        print(f"{N:4d}   {N:6d}         {err:.4e}"
              + (f"                     {prev/err:.3f}" if prev else ""))
        prev = err
