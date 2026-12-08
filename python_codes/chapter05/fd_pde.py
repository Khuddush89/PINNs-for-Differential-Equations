# Program 5.2: classical reference solvers for Chapter 5: the five-point
# finite-difference method for the Poisson equation, explicit (FTCS) and
# Crank-Nicolson schemes for the heat equation, upwind and Lax-Wendroff
# schemes for advection, the leapfrog scheme for the wave equation, and
# the Cole-Hopf solution of the viscous Burgers equation by quadrature.
import math, numpy as np
import scipy.sparse as sp, scipy.sparse.linalg as spla

def poisson5(f, g, n):
    """-Laplace u = f on the unit square, u = g on the boundary, with
    n x n interior points (h = 1/(n+1)); returns the full (n+2)^2 grid."""
    h = 1/(n + 1); x = np.linspace(0, 1, n + 2); X, Y = np.meshgrid(x, x, indexing="ij")
    U = g(X, Y).astype(float); T = sp.diags([-1.0, 2.0, -1.0], [-1, 0, 1], (n, n))
    A = (sp.kron(T, sp.eye(n)) + sp.kron(sp.eye(n), T))/h**2
    b = f(X[1:-1, 1:-1], Y[1:-1, 1:-1])
    b[0, :] += U[0, 1:-1]/h**2; b[-1, :] += U[-1, 1:-1]/h**2
    b[:, 0] += U[1:-1, 0]/h**2; b[:, -1] += U[1:-1, -1]/h**2
    U[1:-1, 1:-1] = spla.spsolve(A.tocsc(), b.reshape(-1)).reshape(n, n)
    return X, Y, U

def heat(u0, kappa, T, nx, nt, theta):
    """u_t = kappa u_xx on [0,1], u = 0 at both ends, theta-scheme
    (theta = 0: FTCS, theta = 1/2: Crank-Nicolson); returns x, u(x,T)."""
    h, k = 1/nx, T/nt; x = np.linspace(0, 1, nx + 1); u = u0(x)[1:-1].astype(float)
    n = nx - 1; L = sp.diags([1.0, -2.0, 1.0], [-1, 0, 1], (n, n))*kappa/h**2
    A = (sp.eye(n) - theta*k*L).tocsc(); B = sp.eye(n) + (1 - theta)*k*L
    for _ in range(nt):
        u = spla.spsolve(A, B @ u) if theta else B @ u
    return x, np.concatenate([[0.0], u, [0.0]])

def advect(u0, beta, T, nx, nt, scheme):
    """u_t + beta u_x = 0 on [0, 2 pi), periodic; upwind or Lax-Wendroff."""
    h, k = 2*math.pi/nx, T/nt; x = h*np.arange(nx); u = u0(x); c = beta*k/h
    for _ in range(nt):
        um, up = np.roll(u, 1), np.roll(u, -1)
        u = u - c*(u - um) if scheme == "upwind" else \
            u - c/2*(up - um) + c*c/2*(up - 2*u + um)
    return x, u

def wave(u0, v0, c, T, nx, nt):
    """u_tt = c^2 u_xx on [0,1], u = 0 at the ends, leapfrog scheme with a
    Taylor start; returns x, u(x,T)."""
    h, k = 1/nx, T/nt; x = np.linspace(0, 1, nx + 1); r2 = (c*k/h)**2
    lap = lambda u: np.concatenate([[0.0], u[2:] - 2*u[1:-1] + u[:-2], [0.0]])
    uold = u0(x); u = uold + k*v0(x) + r2/2*lap(uold)
    for _ in range(nt - 1):
        uold, u = u, 2*u - uold + r2*lap(u)
    return x, u

def burgers_exact(x, t, nu, m=4001):
    """Cole-Hopf solution of u_t + u u_x = nu u_xx, u(x,0) = -sin(pi x),
    by trapezoidal quadrature of the heat-kernel integrals."""
    x = np.atleast_1d(x).astype(float); out = np.empty_like(x)
    if t == 0: return -np.sin(math.pi*x)
    s = math.sqrt(4*nu*t); eta = np.linspace(-8*s, 8*s, m)
    for i, xi in enumerate(x):
        y = xi - eta
        E = -np.cos(math.pi*y)/(2*math.pi*nu) - eta**2/(4*nu*t); w = np.exp(E - E.max())
        out[i] = -np.trapezoid(np.sin(math.pi*y)*w, eta)/np.trapezoid(w, eta)
    return out

if __name__ == "__main__":
    pi = math.pi
    for n in (15, 31, 63):
        X, Y, U = poisson5(lambda x, y: 2*pi**2*np.sin(pi*x)*np.sin(pi*y), lambda x, y: 0*x, n)
        print(f"five-point Poisson, h = 1/{n + 1}: max error "
              f"{np.abs(U - np.sin(pi*X)*np.sin(pi*Y)).max():.3e}")
    x, u = heat(lambda x: np.sin(pi*x), 1.0, 0.1, 50, 5, 0.5)
    print(f"Crank-Nicolson heat, h = k = 0.02, t = 0.1: error {np.abs(u - np.exp(-pi**2*0.1)*np.sin(pi*x)).max():.3e}")
    x, u = wave(lambda x: np.sin(pi*x), lambda x: 0*x, 1.0, 1.0, 100, 100)
    print(f"leapfrog wave, c k/h = 1: error {np.abs(u - np.cos(pi)*np.sin(pi*x)).max():.3e}")
    nu = 0.01/pi; xs = np.array([-0.5, 0.0, 0.5])
    print("Burgers (Cole-Hopf), t = 0.5:", " ".join(f"{v:.6f}" for v in burgers_exact(xs, 0.5, nu)))
    print("  check with 8001 nodes:     ", " ".join(f"{v:.6f}" for v in burgers_exact(xs, 0.5, nu, 8001)))
