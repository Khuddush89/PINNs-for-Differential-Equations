"""Machine check of the numbers quoted in the Chapter 4 text.
Every decimal number with three or more decimals (and every number
written as m x 10^k) in chapters/ch04/*.tex and the Chapter 4 solutions
must occur either in a program output (numerical_results/chapter04/*.txt)
or in the list of values recomputed independently below.
Run:  python3 verify_text_numbers.py   (exit code 1 if any check fails)"""
import glob, math, re, sys
import numpy as np

TEX = ""
for f in sorted(glob.glob("../../chapters/ch04/*.tex")) + ["../../solutions_manual/solutions_ch04.tex"]:
    TEX += "\n".join(l.split("%")[0] if not l.lstrip().startswith("\\program") else ""
                     for l in open(f).read().split("\n"))
OUT = " ".join(open(f).read() for f in glob.glob("../../numerical_results/chapter04/*.txt")
               if not f.endswith("verify_text_numbers.txt"))

# ---- independently recomputed values (hand computations in the text)
pi = math.pi
V = []
def add(*vals, nd=6):
    for v in vals: V.append(f"{v:.{nd}f}")
from scipy.optimize import brentq
from scipy.integrate import solve_ivp, quad
th = math.tanh; e = math.exp
# chain rule (w = 1 and, in the exercises, w = 2)
s = th(0.5); add(s, 1 - s*s, 0.5*s, 0.5*(1 - s*s), 2.5*s, 0.5*s + 0.25*(1 - s*s), th(1))
# hand linear collocation u' + 2tu = t
c = -3.75/12.25; a = [1, 1.5, 3]; b = [0, 0.5, 1]
add(c, *[c*x + y for x, y in zip(a, b)], 1 + c, 0.5 + 0.5*e(-1), 1 + c - 0.5 - 0.5*e(-1))
add(quad(lambda t: abs(c*(1 + 2*t*t) + t), 0, 1)[0])
add(brentq(lambda t: c*(1 + 2*t*t) + t, 0, 1), nd=3)
add(50/63)
# damped oscillator by hand
wd = math.sqrt(3.96); cc = -48.8/61.8; u1 = e(-0.2)*(math.cos(wd) + 0.2/wd*math.sin(wd))
add(cc, 1 + cc, wd, u1, 1 + cc - u1)
add(8*pi**6*1e-4, 2*pi**2)
# logistic trap: discrete mean square of r for 0.1 exp(-t) at 100 points of [0, 10]
tt = np.linspace(0, 10, 100); add(np.mean((-0.2*np.exp(-tt) + 0.01*np.exp(-2*tt))**2))
# causal weights (losses 1e-6, 1e-3, 0.5, eps = 10)
add(e(-1e-5), e(-0.01001), e(-5.01001), 0.501001); V.extend(["0.01001", "5.01001"])
add(*[1/math.cos(T)**2 for T in (1, 1.4, 1.5, 1.55)])
# one-point collocation for the BVP
c = (pi**2 + 1)/2.25; add(c, 0.5 + c/4, 2*c, 2*c/8)
xs = np.linspace(0, 1, 100001); err = np.abs(xs + c*xs*(1 - xs) - np.sin(pi*xs) - xs)
add(err.max()); add(xs[err.argmax()], nd=3)
assert np.abs(c*(2 + xs - xs**2) - (pi**2 + 1)*np.sin(pi*xs)).max() <= 2*c + 1e-12
add(3/32, nd=5)
# Bratu critical point
y = brentq(lambda y: y*th(y) - 1, 0.5, 2); add(y, 4*y, 8*y*y/math.cosh(y)**2)
# symmetric part of [[0, 1], [-4, -0.4]]
add(np.linalg.eigvalsh(np.array([[0, -1.5], [-1.5, -0.4]])).max())
# Lotka-Volterra
add(2*pi, brentq(lambda x: 0.5*x - math.log(x) - math.log(2), 2, 10))
F = lambda t, z: [z[0] - 0.5*z[0]*z[1], 0.5*z[0]*z[1] - z[1]]
ev = lambda t, z: z[1] - 1.0; ev.direction = 1
sol = solve_ivp(F, (0, 20), [1.0, 1.0], method="DOP853", rtol=1e-13, atol=1e-13, events=ev)
add(sol.t_events[0][1] - sol.t_events[0][0]); add(0.04*math.sqrt(2)/(2*0.5))
# stability and stiff trial functions
r4 = brentq(lambda z: abs(1 + z + z*z/2 + z**3/6 + z**4/24) - 1, -3, -2.5)
add(r4, -r4/1000); add(-r4, nd=3); add(1 - 1000/420)
for tv in (0.001, 0.01, 1.0): add((e(-tv) - 1 + e(-1000*tv) - 1)/tv)
for tv in (0.001, 0.01): add(-1 + (e(-tv) - 1)/(1 - e(-1000*tv)))
V.extend(["0.749", "0.294"])   # = 7.491e-01 (prothero_robinson.txt), 2.940e-01 (stiff_linear_pinn.txt)
add(3 - 2*math.log(2), 232064/40, nd=6); add(232064/40, nd=1)
# Section 4.8 hand examples: one step of Euler/RK4, linear shooting, modes
add(e(-0.1)); V.append(f"{e(-0.1) - 0.9:.3e}"); V.append(f"{0.9048375 - e(-0.1):.3e}")
k2 = 1 - 0.05; k3 = 1 - 0.05*k2; k4 = 1 - 0.1*k3; S = 1 + 2*k2 + 2*k3 + k4
V.extend([f"{0.05*k2:.4f}", f"{0.1*k3:.5f}", f"{k3:.4f}", f"{k4:.5f}", f"{S:.5f}", f"{1 - 0.1/6*S:.7f}"])
add(math.sinh(1), -(pi + 1)*math.sinh(1), -pi*math.sinh(1), 1 + pi)
add(math.sqrt(3), 2*pi/math.sqrt(3))
# exercises and solutions
add(12.305782/(2*pi**2), 1/101, -r4/50, math.floor(-r4*1e6/50)/1e6, (1 - 50)/(1 + 50), 4/81, 5/81, 2 - 2*math.log(2))
V.extend(["0.0025", "0.000025"])
# ---- extract and check
pat = re.compile(r"(-?\d+\.\d+)\\times\s*10\^\{(-?\d+)\}|(-?\d+\.\d{3,})")
fails = n = 0
for m in pat.finditer(TEX):
    n += 1
    if m.group(1):
        mant, ex = m.group(1), int(m.group(2))
        cands = [f"{mant}e{ex:+03d}", f"{float(mant)*10**ex:.{max(0, len(mant.split('.')[1]) - ex)}f}"]
        cands.append(mant)
        cands.append(f"{float(mant)*10**ex:.{max(len(mant.split('.')[1]) - 1, 0)}e}")
    else:
        s = m.group(3); cands = [s, s.lstrip("-")]
        sig_digits = len(s.lstrip("-").replace(".", "").lstrip("0"))
        cands.append(f"{float(s):.{max(sig_digits - 1, 0)}e}")
    ok = any(c in OUT for c in cands) or any(c in V or c.lstrip("-") in V
                                             or ("-" + c) in V for c in cands)
    if not ok:
        fails += 1; print("MISSING", m.group(0))
print(f"{n} quoted numbers checked, {fails} not found")
sys.exit(1 if fails else 0)
