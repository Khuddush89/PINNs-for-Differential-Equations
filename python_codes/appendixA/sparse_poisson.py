import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as spl
n = 99; h = 1/(n + 1); x = np.linspace(h, 1 - h, n)
A = sp.diags([-1.0, 2.0, -1.0], [-1, 0, 1], shape=(n, n))/h**2
u = spl.spsolve(A.tocsc(), np.pi**2*np.sin(np.pi*x))     # -u'' = f, u(0) = u(1) = 0
print(f"max error {np.abs(u - np.sin(np.pi*x)).max():.2e}")
