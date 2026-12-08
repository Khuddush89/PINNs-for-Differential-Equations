# Program 2.14: gradient descent, heavy-ball momentum and Adam written
# from scratch, applied to f(x, y) = (x^2 + 25 y^2)/2 from (1, 1)
import numpy as np

grad = lambda p: np.array([p[0], 25*p[1]])
f = lambda p: 0.5*(p[0]**2 + 25*p[1]**2)

def gd(p, eta, n):
    out = [p.copy()]
    for _ in range(n):
        p = p - eta*grad(p); out.append(p.copy())
    return out

def momentum(p, eta, beta, n):                    # PyTorch convention
    v, out = np.zeros_like(p), [p.copy()]
    for _ in range(n):
        v = beta*v + grad(p); p = p - eta*v; out.append(p.copy())
    return out

def adam(p, eta, n, b1=0.9, b2=0.999, eps=1e-8):
    m, v, out = np.zeros_like(p), np.zeros_like(p), [p.copy()]
    for k in range(1, n + 1):
        g = grad(p)
        m = b1*m + (1 - b1)*g; v = b2*v + (1 - b2)*g**2
        mhat, vhat = m/(1 - b1**k), v/(1 - b2**k)   # bias correction
        p = p - eta*mhat/(np.sqrt(vhat) + eps); out.append(p.copy())
    return out

if __name__ == "__main__":
    p0 = np.array([1.0, 1.0])
    runs = {"GD (eta=0.07)": gd(p0, 0.07, 100),
            "momentum (eta=1/9, beta=4/9)": momentum(p0, 1/9, 4/9, 100),
            "Adam (eta=0.1)": adam(p0, 0.1, 100)}
    for name, path in runs.items():
        print(name)
        for k in range(5):
            print(f"  k={k+1}: ({path[k+1][0]: .6f}, {path[k+1][1]: .6f})"
                  f"  f = {f(path[k+1]):.6f}")
        print(f"  f after 25, 50, 100 steps: {f(path[25]):.3e}, "
              f"{f(path[50]):.3e}, {f(path[100]):.3e}")
