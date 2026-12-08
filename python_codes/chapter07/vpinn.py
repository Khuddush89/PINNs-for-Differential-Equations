# Program 7.9: variational PINNs for -u'' = f on (-1, 1), u(+-1) = 0, built into
# the trial function u = (1 - x^2) N(x).  Test functions
#   phi_k = P_{k+1} - P_{k-1}, k = 1..K (Legendre polynomials; phi_k(+-1) = 0),
# variational residuals R_k = int u' phi_k' - int f phi_k, loss = sum R_k^2.
#   (a) smooth:  u = (1 - x^2) e^x;
#   (b) rough:   u = |x|^1.5 - 1, f = -0.75 |x|^-0.5 (unbounded at 0).
# Compared: strong-form PINN (100 points, x = 0 excluded), VPINN (K = 20),
# hp-VPINN (4 elements, 5 local test functions each) and the Legendre-Galerkin
# method with the same 20 basis functions.  Integrals: 100-point Gauss-Legendre
# on each of [-1, 0] and [0, 1] (each element for hp-VPINN).
import numpy as np, torch
from numpy.polynomial import legendre as Lg
from pinn_lib import mlp, train, d, Timer

cases = {"(a) smooth": (lambda x: (1 - x**2)*np.exp(x), lambda x: (x**2 + 4*x + 1)*np.exp(x)),
         "(b) rough":  (lambda x: np.abs(x)**1.5 - 1, lambda x: -0.75*np.abs(x)**-0.5)}
def gauss(a, b, n=100):
    z, w = Lg.leggauss(n); return (b - a)/2*z + (a + b)/2, (b - a)/2*w
def tests(K, x, a=-1.0, b=1.0):                 # phi_k and phi_k' on [a, b] at x
    xi = 2*(x - a)/(b - a) - 1; V, dV = [], []
    for k in range(1, K + 1):
        c = np.zeros(k + 2); c[k + 1], c[k - 1] = 1, -1
        V.append(Lg.legval(xi, c)); dV.append(Lg.legval(xi, Lg.legder(c))*2/(b - a))
    return np.array(V), np.array(dV)
xt = np.linspace(-1, 1, 2001)
print("case         method          max error   time (s)")
out = {}
for cname, (ue, f) in cases.items():
    # Legendre-Galerkin with 20 basis functions
    q1, w1 = gauss(-1, 0); q2, w2 = gauss(0, 1); xq, wq = np.r_[q1, q2], np.r_[w1, w2]
    V, dV = tests(20, xq); A = (dV*wq) @ dV.T; bvec = (V*wq) @ f(xq)
    c = np.linalg.solve(A, bvec); Vt, _ = tests(20, xt); ug = c @ Vt
    print(f"{cname:12s} Galerkin K=20   {np.abs(ug - ue(xt)).max():.3e}    0.0")
    out[cname[:3] + "gal"] = ug
    for method in ("PINN", "VPINN", "hp-VPINN"):
        net = mlp(seed=0); u = lambda x: (1 - x**2)*net(x)
        if method == "PINN":
            X = torch.linspace(-1, 1, 101); X = ((X[:-1] + X[1:])/2).reshape(-1, 1)   # midpoints, 0 excluded
            FX = torch.tensor(f(X.numpy()))
            def loss():
                x = X.clone().requires_grad_(True); return torch.mean((d(d(u(x), x), x) + FX)**2)
        else:
            if method == "VPINN": els = [(-1.0, 1.0, 20)]
            else: els = [(-1.0, -0.5, 5), (-0.5, 0.0, 5), (0.0, 0.5, 5), (0.5, 1.0, 5)]
            blocks = []
            for a, b, K in els:
                if a < 0 < b: qa, wa = gauss(a, 0); qb, wb = gauss(0, b); xe, we = np.r_[qa, qb], np.r_[wa, wb]
                else: xe, we = gauss(a, b)
                V, dV = tests(K, xe, a, b)
                blocks.append((torch.tensor(xe).reshape(-1, 1), torch.tensor(dV*we), torch.tensor((V*we) @ f(xe))))
            def loss():
                L = 0
                for xe, dVw, fb in blocks:
                    x = xe.clone().requires_grad_(True); R = dVw @ d(u(x), x).ravel() - fb
                    L = L + torch.sum(R**2)
                return L
        with Timer() as tm: train(net.parameters(), loss, adam=3000, lbfgs=1000)
        with torch.no_grad(): up = u(torch.tensor(xt).reshape(-1, 1)).numpy().ravel()
        print(f"{'':12s} {method:14s}  {np.abs(up - ue(xt)).max():.3e}   {tm.s:5.1f}")
        out[cname[:3] + method] = up
np.savez("../../numerical_results/chapter07/vpinn.npz", xt=xt, **{k.replace("(", "").replace(")", "").replace("-", ""): v for k, v in out.items()})
