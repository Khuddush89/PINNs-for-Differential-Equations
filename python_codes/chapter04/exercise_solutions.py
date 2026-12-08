"""Numerical answers to the Chapter 4 exercises (solutions manual).
The independent parts run in parallel worker processes; the output is
printed in exercise order and does not depend on the number of workers."""
import math, numpy as np, torch
from multiprocessing import Pool
from scipy.optimize import brentq
from ode_pinn import mlp, points, d, train, causal_loss, max_error
from classical import rk4

def hand():
    out = []
    s = math.tanh(1.0)
    N, Nd = 0.5*s, 0.5*2*(1 - s*s)
    out.append(f"A1: N = {N:.6f}, N' = {Nd:.6f}, u(5) = {5*N:.6f}, u'(5) = {N + 0.5*Nd:.6f}")
    c = -21/91
    out.append(f"A2: c = {c:.6f}, u(2) = {1 + 2*c:.6f}, exact {0.5 + 0.5*math.exp(-4):.6f}")
    out.append("A6: eps = 1: " + ", ".join(f"{math.exp(-0.1*k):.6f}" for k in range(4))
               + "; eps = 10: " + ", ".join(f"{math.exp(-k):.6f}" for k in range(4)))
    out.append(f"A7: Euler h <= {2/50:.6f}, RK4 h <= {2.785294/50:.6f}")
    out.append(f"A8: implicit Euler u_1 = {1/101:.6f}, explicit Euler u_1 = {1 - 100:.0f}")
    out.append(f"A9: drift at t = 0.2: {8*math.pi**6*0.2**4:.6f}, "
               f"relative {8*math.pi**6*0.2**4/(2*math.pi**2):.6f}")
    out.append(f"A10: U_1 = {4/81:.6f}, U_2 = {5/81:.6f}")
    out.append(f"A12: V(2,2) = {2 - 2*math.log(2):.6f}")
    # B11: trapezoidal rule for the stiff system with h = 0.1
    A = 0.5*np.array([[-1001.0, 999.0], [999.0, -1001.0]]); h = 0.1
    M = np.linalg.solve(np.eye(2) - h/2*A, np.eye(2) + h/2*A); u = np.array([2.0, 0.0])
    for _ in range(10): u = M @ u
    ex = np.exp(-1.0)*np.ones(2) + np.exp(-1000.0)*np.array([1, -1])
    Mi = np.linalg.inv(np.eye(2) - h*A); v = np.array([2.0, 0.0])
    for _ in range(10): v = Mi @ v
    out.append(f"B11: R(-100) trapezoidal = {(1 - 50)/(1 + 50):.6f}, implicit Euler = {1/101:.6f}; "
               f"errors at t = 1: trapezoidal {np.abs(u - ex).max():.3e}, implicit Euler "
               f"{np.abs(v - ex).max():.3e}")
    # B12: orders of Euler and RK4 for Lotka-Volterra
    F = lambda t, z: np.array([z[0] - 0.5*z[0]*z[1], 0.5*z[0]*z[1] - z[1]])
    zr = rk4(F, 0, [1.0, 1.0], 10, 20000)[1][-1]
    from classical import euler
    pe = pr = None; rows = []
    for n in (100, 200, 400, 800):
        ee = np.abs(euler(F, 0, [1.0, 1.0], 10, n)[1][-1] - zr).max()
        er = np.abs(rk4(F, 0, [1.0, 1.0], 10, n)[1][-1] - zr).max()
        rows.append(f"n = {n}: Euler {ee:.3e}" + ("" if pe is None else f" (order {math.log2(pe/ee):.2f})")
                    + f", RK4 {er:.3e}" + ("" if pr is None else f" (order {math.log2(pr/er):.2f})"))
        pe, pr = ee, er
    out.append("B12: " + "\n     ".join(rows))
    # B8: Bratu with lambda = 2 (exact branches)
    g = lambda th: th - 2*math.cosh(th/4)
    t1, t2 = brentq(g, 0.1, 4.8), brentq(g, 4.8, 20)
    out.append(f"B8: theta = {t1:.6f}, {t2:.6f}; u(1/2) = {2*math.log(math.cosh(t1/4)):.6f}, "
               f"{2*math.log(math.cosh(t2/4)):.6f}")
    # C2: integral form of the spurious logistic loss
    I = (0.04/2*(1 - math.exp(-20)) - 2*0.2*0.01/3*(1 - math.exp(-30))
         + 0.0001/4*(1 - math.exp(-40)))/10
    out.append(f"C2: (1/10) int_0^10 r^2 dt = {I:.6f}")
    # C8: least-squares collocation for -u'' = pi^2 sin(pi x), u = x(1-x)(c0 + c1 x)
    xs = np.array([0.25, 0.5, 0.75])
    # u = c0 (x - x^2) + c1 (x^2 - x^3); -u'' = 2 c0 + c1 (6x - 2)
    Am = np.stack([2*np.ones(3), 6*xs - 2], 1); b = np.pi**2*np.sin(np.pi*xs)
    c0, c1 = np.linalg.lstsq(Am, b, rcond=None)[0]
    out.append(f"C8: c0 = {c0:.6f}, c1 = {0.0 if abs(c1) < 1e-12 else c1:.6f}, u(1/2) = {0.25*(c0 + 0.5*c1):.6f} (exact 1)")
    return "\n".join(out)

def b1():
    t = points(0, 1, 256); net = mlp(width=32, depth=2, seed=0); u = lambda s: 1 + s*net(s)
    h = train(net.parameters(), lambda: torch.mean((d(u(t), t) + 50*u(t))**2), adam=3000, lbfgs=500)
    return f"B1: k = 50, 256 points: loss {h[-1]:.3e}, max error {max_error(u, lambda s: torch.exp(-50*s), 0, 1):.3e}"

def b2():
    T = 1.5; net = mlp(width=64, depth=2, seed=0); u = lambda s: s*net(s/T); t = points(0, T, 201)
    h = train(net.parameters(), lambda: torch.mean((d(u(t), t) - 1 - u(t)**2)**2), adam=4000, lbfgs=1000)
    e = max_error(u, torch.tan, 0, T)
    return f"B2: Riccati T = 1.5, width 64, 201 points: loss {h[-1]:.3e}, max error {e:.3e}"

def b3():
    res = []
    for eps in (1.0, 100.0):
        T = 10.0; net = mlp(width=32, depth=2, seed=0); u = lambda s: 0.1 + s*net(s/T); t = points(0, T, 100)
        r2 = lambda: (d(u(t), t) - u(t)*(1 - u(t)))**2
        train(net.parameters(), lambda: causal_loss(r2(), 20, eps), adam=4000, lbfgs=0)
        train(net.parameters(), lambda: r2().mean(), adam=0, lbfgs=1000)
        res.append(f"eps = {eps:g}: loss {r2().mean().item():.3e}, max error "
                   f"{max_error(u, lambda s: 1/(1 + 9*torch.exp(-s)), 0, T):.3e}")
    return "B3: logistic, causal " + "; ".join(res)

def b4():
    w = 2*math.pi; a, b = 1.0, 0.0; err = 0.0
    for k in range(4):
        tk = 2.0*k; net = mlp(width=32, depth=3, seed=0)
        u = lambda s, a=a, b=b, tk=tk: a + b*(s - tk) + (s - tk)**2*net((s - tk)/2)
        t = points(tk, tk + 2, 101)
        def loss():
            U = u(t); return torch.mean(((d(d(U, t), t) + w**2*U)/w**2)**2)
        train(net.parameters(), loss, adam=5000, lbfgs=1000)
        te = torch.tensor([[tk + 2.0]], requires_grad=True); ue = u(te); a, b = ue.item(), d(ue, te).item()
        err = max(err, max_error(u, lambda s: torch.cos(w*s), tk, tk + 2))
    return f"B4: oscillator, 4 windows of 2 periods: max error {err:.3e}"

def b5():
    from scipy.integrate import solve_ivp
    ref = solve_ivp(lambda t, y: [y[1], -math.sin(y[0])], (0, 10), [2.5, 0.0], method="DOP853",
                    rtol=1e-13, atol=1e-13, dense_output=True)
    a, b, err, L = 2.5, 0.0, 0.0, 1.0
    for k in range(10):
        tk = k*L; net = mlp(width=32, depth=3, seed=0)
        u = lambda s, a=a, b=b, tk=tk: a + b*(s - tk) + (s - tk)**2*net((s - tk)/L)
        t = points(tk, tk + L, 51)
        def loss():
            U = u(t); return torch.mean((d(d(U, t), t) + torch.sin(U))**2)
        train(net.parameters(), loss, adam=3000, lbfgs=1000)
        te = torch.tensor([[tk + L]], requires_grad=True); ue = u(te); a, b = ue.item(), d(ue, te).item()
        s = torch.linspace(tk, tk + L, 201).reshape(-1, 1)
        with torch.no_grad(): err = max(err, np.abs(u(s).numpy().ravel() - ref.sol(s.numpy().ravel())[0]).max())
    return f"B5: pendulum, 10 windows of length 1: max error {err:.3e}"

def b6():
    pi = math.pi; x = points(0, 1, 51); x0 = torch.zeros(1, 1, requires_grad=True)
    net = mlp(width=32, depth=2, seed=0); u = lambda s: s + (1 - s)*net(s)
    res = lambda: -d(d(u(x), x), x) + u(x) - (pi**2 + 1)*torch.sin(pi*x) - x
    robin = lambda: ((d(u(x0), x0) - u(x0) - (pi + 1))**2).sum()
    h = train(net.parameters(), lambda: torch.mean(res()**2) + 100*robin(), adam=3000, lbfgs=1000)
    e = max_error(u, lambda s: torch.sin(pi*s) + s, 0, 1)
    return f"B6: Robin penalty weight 100: loss {h[-1]:.3e}, max error {e:.3e}"

def b7():
    eps = 0.005; x = points(0, 1, 401); net = mlp(width=32, depth=3, seed=0)
    u = lambda s: s + s*(1 - s)*net(s)
    h = train(net.parameters(), lambda: torch.mean((-eps*d(d(u(x), x), x) + d(u(x), x))**2),
              adam=5000, lbfgs=2000)
    e = max_error(u, lambda s: torch.expm1(s/eps)/np.expm1(1/eps), 0, 1)
    return f"B7: eps = 0.005, 401 points: loss {h[-1]:.3e}, max error {e:.3e}"

def b8():
    g = lambda th: th - 2*math.cosh(th/4); th = brentq(g, 0.1, 4.8)
    x = points(0, 1, 51); net = mlp(width=32, depth=2, seed=0); u = lambda s: s*(1 - s)*net(s)
    h = train(net.parameters(), lambda: torch.mean((d(d(u(x), x), x) + 2*torch.exp(u(x)))**2),
              adam=4000, lbfgs=1000)
    ex = lambda s: -2*torch.log(torch.cosh((s - 0.5)*th/2)/math.cosh(th/4))
    return f"B8: Bratu lambda = 2, PINN: loss {h[-1]:.3e}, error to branch 1 {max_error(u, ex, 0, 1):.3e}"

def b9():
    true = np.array([1.0, 0.5, 1.0, 0.5]); T = 10.0
    F = lambda t, z: np.array([z[0] - 0.5*z[0]*z[1], 0.5*z[0]*z[1] - z[1]])
    tr, Zr = rk4(F, 0, [1.0, 1.0], T, 10000); rng = np.random.default_rng(1)
    idx = np.arange(0, 10001, 500); td = torch.tensor(tr[idx]).reshape(-1, 1)
    Zd = torch.tensor(Zr[idx]*(1 + 0.05*rng.standard_normal((21, 2))))
    net = mlp(n_out=2, width=32, depth=3, seed=0); p = torch.full((4,), math.log(0.8), requires_grad=True)
    t = points(0, T, 201)
    def loss():
        A, B, C, D = torch.exp(p); Z = net(t/T); x, y = Z[:, :1], Z[:, 1:]
        return (torch.mean((d(x, t) - (A*x - B*x*y))**2 + (d(y, t) - (D*x*y - C*y))**2)
                + torch.mean((net(td/T) - Zd)**2))
    train(list(net.parameters()) + [p], loss, adam=8000, lbfgs=2000)
    est = torch.exp(p).detach().numpy()
    return "B9: 5% noise: estimates " + ", ".join(f"{v:.4f}" for v in est) + \
           f"; largest relative error {np.max(np.abs(est - true)/true):.2e}"

def b10():
    beta, gam, T = 1.5, 0.5, 20.0
    F = lambda t, z: np.array([-beta*z[0]*z[1], beta*z[0]*z[1] - gam*z[1]])
    tr, Zr = rk4(F, 0, [0.99, 0.01], T, 20000); i = Zr[:, 1].argmax(); out = []
    for form in ("direct", "log I"):
        net = mlp(n_out=2, width=32, depth=3, seed=0); t = points(0, T, 200)
        def z(s):               # (S, I); in the second form I = 0.01 exp(w)
            Y = s*net(s/T); S = 0.99 + Y[:, :1]
            return S, (0.01 + Y[:, 1:] if form == "direct" else Y[:, 1:])
        def r2():
            S, V = z(t)
            if form == "direct": return (d(S, t) + beta*S*V)**2 + (d(V, t) - beta*S*V + gam*V)**2
            I = 0.01*torch.exp(V); return (d(S, t) + beta*S*I)**2 + (d(V, t) - beta*S + gam)**2
        train(net.parameters(), lambda: causal_loss(r2(), 20, 10.0), adam=5000, lbfgs=0)
        train(net.parameters(), lambda: r2().mean(), adam=0, lbfgs=2000)
        with torch.no_grad():
            S, V = z(torch.tensor(tr).reshape(-1, 1))
            I = V if form == "direct" else 0.01*torch.exp(V)
            Z = torch.cat([S, I], 1).numpy()
        j = Z[:, 1].argmax()
        out.append(f"{form}: max error {np.abs(Z - Zr).max():.3e}, peak I = {Z[j, 1]:.4f} at t = {tr[j]:.2f}")
    return ("B10: SIR, causal PINN, " + "; ".join(out) +
            f"\n     reference peak I = {Zr[i, 1]:.4f} at t = {tr[i]:.2f}")

def c1():
    wd = math.sqrt(3.96); T = 5.0
    ex = lambda s: torch.exp(-0.2*s)*(torch.cos(wd*s) + 0.2/wd*torch.sin(wd*s))
    t = points(0, T, 101); net = mlp(width=32, depth=3, seed=0); u = lambda s: 1 + (s/T)**2*net(s/T)
    def loss():
        U = u(t); U1 = d(U, t); return torch.mean((d(U1, t) + 0.4*U1 + 4*U)**2)
    h = train(net.parameters(), loss, adam=4000, lbfgs=1000)
    return f"C1: hard factor (t/T)^2: loss {h[-1]:.3e}, max error {max_error(u, ex, 0, T):.3e}"

def c3():
    pi = math.pi; x = points(0, 1, 51); x0 = torch.zeros(1, 1, requires_grad=True)
    x1 = torch.ones(1, 1); out = []
    for form in ("naive", "corrected"):
        net = mlp(width=32, depth=2, seed=0)
        if form == "naive":     # u'(0) = pi + 1 and u(1) = 1, but also u(0) = -pi
            u = lambda s: 1 + (pi + 1)*(s - 1) + (1 - s)*s**2*net(s)
        else:
            u = lambda s: 1 + (pi + 1)*(s - 1) + net(s) - net(x1) - (s - 1)*d(net(x0), x0)
        res = lambda: -d(d(u(x), x), x) + u(x) - (pi**2 + 1)*torch.sin(pi*x) - x
        h = train(net.parameters(), lambda: torch.mean(res()**2), adam=3000, lbfgs=1000)
        s = torch.linspace(0, 1, 2001).reshape(-1, 1)
        e = (u(s) - torch.sin(pi*s) - s).abs().max().item()
        out.append(f"{form}: loss {h[-1]:.3e}, max error {e:.3e}")
    return "C3: " + "; ".join(out)

def c6():
    tg, kg = torch.meshgrid(torch.linspace(0, 1, 41), torch.linspace(0.5, 10, 39), indexing="ij")
    t = tg.reshape(-1, 1).clone().requires_grad_(True); k = kg.reshape(-1, 1)
    net = mlp(n_in=2, width=40, depth=3, seed=0); u = lambda s, kk: 1 + s*net(torch.cat([s, kk/10], 1))
    train(net.parameters(), lambda: torch.mean((d(u(t, k), t) + k*u(t, k))**2), adam=5000, lbfgs=2000)
    s = torch.linspace(0, 1, 501).reshape(-1, 1); res = []
    for kv in (0.5, 2.0, 5.0, 10.0):
        with torch.no_grad():
            res.append(f"k = {kv:g}: {(u(s, torch.full_like(s, kv)) - torch.exp(-kv*s)).abs().max().item():.3e}")
    return "C6: k in [0.5, 10]: " + ", ".join(res)

def c7():
    from scipy.integrate import solve_ivp
    mu, T = 5.0, 12.0
    ref = solve_ivp(lambda t, y: [y[1], mu*(1 - y[0]**2)*y[1] - y[0]], (0, T), [2.0, 0.0],
                    method="Radau", rtol=1e-12, atol=1e-12, dense_output=True)
    res = []
    for L in (1.0, 0.5):
        a, b, err = 2.0, 0.0, 0.0
        for k in range(int(T/L)):
            tk = k*L; net = mlp(width=32, depth=3, seed=0)
            u = lambda s, a=a, b=b, tk=tk: a + b*(s - tk) + (s - tk)**2*net((s - tk)/L)
            t = points(tk, tk + L, 51)
            def loss():
                X = u(t); X1 = d(X, t); return torch.mean((d(X1, t) - mu*(1 - X**2)*X1 + X)**2)
            train(net.parameters(), loss, adam=3000, lbfgs=1000)
            te = torch.tensor([[tk + L]], requires_grad=True); ue = u(te); a, b = ue.item(), d(ue, te).item()
            s = torch.linspace(tk, tk + L, 201).reshape(-1, 1)
            with torch.no_grad(): err = max(err, np.abs(u(s).numpy().ravel() - ref.sol(s.numpy().ravel())[0]).max())
        res.append(f"L = {L:g}: max error {err:.3e}")
    return "C7: van der Pol mu = 5 on [0,12]: " + "; ".join(res)

def _call(f):
    torch.set_num_threads(1)
    return f()

if __name__ == "__main__":
    parts = [hand, b1, b2, b3, b4, b5, b6, b7, b8, b9, b10, c1, c3, c6, c7]
    with Pool(8) as pool:
        for text in pool.map(_call, parts, chunksize=1):
            print(text)
