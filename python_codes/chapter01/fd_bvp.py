# Program 1.5: finite differences for y'' = y + x, y(0) = 0, y(1) = 1
import numpy as np

def thomas(a, b, c, d):
    """Solve a tridiagonal system with sub-diagonal a, diagonal b,
    super-diagonal c and right-hand side d (a[0], c[-1] unused)."""
    n = len(b); cp = np.zeros(n); dp = np.zeros(n)
    cp[0], dp[0] = c[0]/b[0], d[0]/b[0]
    for i in range(1, n):
        m = b[i] - a[i]*cp[i-1]
        cp[i] = c[i]/m if i < n - 1 else 0.0
        dp[i] = (d[i] - a[i]*dp[i-1])/m
    y = np.zeros(n); y[-1] = dp[-1]
    for i in range(n - 2, -1, -1):
        y[i] = dp[i] - cp[i]*y[i+1]
    return y

def fd_solve(N, alpha=0.0, beta=1.0):
    h = 1.0/N; x = np.linspace(0, 1, N + 1)[1:-1]; n = N - 1
    a, c = np.ones(n), np.ones(n)
    b = -(2 + h**2)*np.ones(n)
    d = h**2*x; d[0] -= alpha; d[-1] -= beta
    return x, thomas(a, b, c, d)

if __name__ == "__main__":
    exact = lambda x: 2*np.sinh(x)/np.sinh(1) - x
    x, y = fd_solve(4)
    for xi, yi in zip(x, y):
        print(f"x = {xi:.2f}: y_FD = {yi:.6f}, exact = {exact(xi):.6f}")
    print("  N      h        max error    ratio")
    prev = None
    for N in [4, 8, 16, 32, 64]:
        x, y = fd_solve(N); err = np.max(np.abs(y - exact(x)))
        r = f"{prev/err:.3f}" if prev else ""
        print(f"{N:4d}  {1/N:.6f}  {err:.4e}   {r}"); prev = err
