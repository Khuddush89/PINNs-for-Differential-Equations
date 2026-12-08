# Program 4.16: stiffness seen by classical solvers.  The system
# u' = A u, A = [[-1001, 999], [999, -1001]]/2, u(0) = (2, 0), has the
# solution u = e^{-t}(1, 1) + e^{-1000 t}(1, -1).  Explicit Euler and RK4
# just inside and just outside their stability limits, implicit Euler with
# large steps, and adaptive explicit (RK45) and implicit (Radau) solvers.
import numpy as np
from scipy.integrate import solve_ivp
from classical import euler, rk4

A = 0.5*np.array([[-1001.0, 999.0], [999.0, -1001.0]])
f = lambda t, u: A @ u
exact = lambda t: np.exp(-t)*np.array([1, 1]) + np.exp(-1000*t)*np.array([1, -1])
print(f"eigenvalues of A: {np.linalg.eigvalsh(A)}, stiffness ratio 1000")
print("method            steps    h          error at t = 1")
for name, method, n in (("explicit Euler", euler, 526), ("explicit Euler", euler, 476),
                        ("RK4", rk4, 371), ("RK4", rk4, 345)):
    t, U = method(f, 0, [2.0, 0.0], 1.0, n)
    print(f"{name:16s}  {n:5d}   {1/n:.6f}   {np.abs(U[-1] - exact(1.0)).max():.3e}")
for n in (10, 100):
    h = 1/n; M = np.linalg.inv(np.eye(2) - h*A); u = np.array([2.0, 0.0])
    for k in range(n): u = M @ u
    print(f"{'implicit Euler':16s}  {n:5d}   {h:.6f}   {np.abs(u - exact(1.0)).max():.3e}")
for meth in ("RK45", "Radau"):
    sol = solve_ivp(f, (0, 1), [2.0, 0.0], method=meth, rtol=1e-6, atol=1e-9)
    print(f"{meth} (rtol 1e-6): {sol.t.size - 1:4d} steps, {sol.nfev:5d} evaluations of f, "
          f"error {np.abs(sol.y[:, -1] - exact(1.0)).max():.3e}")
t, U = euler(f, 0, [2.0, 0.0], 0.05, 21)
print("explicit Euler with h = 1/420 > 2/1000, first steps of u_1 - u_2:")
print("  " + "  ".join(f"{v:.3g}" for v in (U[:8, 0] - U[:8, 1])))
