"""Machine check of the numbers quoted in the Chapter 6 text.
Every decimal number with three or more decimals (and every number
written as m x 10^k) in chapters/ch06/*.tex and the Chapter 6 solutions
must occur either in a program output (numerical_results/chapter06/*.txt)
or in the list of values recomputed independently below.
Run:  python3 verify_text_numbers.py   (exit code 1 if any check fails)"""
import glob, math, re, sys
import numpy as np

TEX = ""
for f in sorted(glob.glob("../../chapters/ch06/*.tex")) + ["../../solutions_manual/solutions_ch06_src.tex"]:
    TEX += "\n".join(l.split("%")[0] if not l.lstrip().startswith("\\program") else ""
                     for l in open(f).read().split("\n"))
OUT = " ".join(open(f).read() for f in glob.glob("../../numerical_results/chapter06/*.txt")
               if not f.endswith("verify_text_numbers.txt"))

pi = math.pi; e = math.exp
V = []
def add(*vals, nd=6):
    for v in vals: V.append(f"{v:.{nd}f}")
def sci(*vals, nd=3):
    for v in vals: V.append(f"{v:.{nd}e}")
# ---- independently recomputed values (hand computations in the text)
from scipy.special import erfc, lambertw
from frac_lib import ml
G = math.gamma
# sec01: Mittag-Leffler values, Riemann-Liouville vs Caputo relaxation
add(math.e, erfc(1), ml(0.5, np.array([-1.0]))[0], math.exp(-1), 1/(math.pi**2*math.sqrt(math.pi)))
add(ml(0.5, np.array([-math.pi**2]))[0]); sci(math.exp(-math.pi**2))
add(1/G(0.5) - ml(0.5, np.array([-1.0]))[0], ml(0.5, np.array([-1.0]), 0.5)[0])
# sec02: Riccati series coefficients, L1 hand step, Adams hand step
add(1/G(1.5), -(1/G(1.5))**2*G(2)/G(2.5))   # c1 and c3 of the Riccati series
b = [2**0.5 - 1, 3**0.5 - 2**0.5, 4**0.5 - 3**0.5]; add(*b)
c = 0.1**-0.5/G(1.5); add(0.1**-0.5, c, c/(c + 1), -0.1**0.5, ml(0.5, np.array([-0.1**0.5]))[0])
V.extend([f"{c/(c+1) - ml(0.5, np.array([-0.1**0.5]))[0]:.3f}", f"{1 - ml(0.5, np.array([-0.1**0.5]))[0]:.3f}"])
yp = 1 - 0.25**0.5/G(1.5); add(yp, 0.25**0.5/G(2.5), 1 + 0.25**0.5/G(2.5)*(-yp - 0.5)); V.append(f"{math.tanh(1):.10f}")
# sec03: first L1 step of the time-fractional diffusion equation, source of the space-fractional problem
k = 1/128; c = k**-0.5/G(1.5); add(c, c/(c + math.pi**2), -math.pi**2*k**0.5, ml(0.5, np.array([-math.pi**2*k**0.5]))[0])
V.extend([f"{math.pi**2*k**0.5:.3f}", f"{ml(0.5, np.array([-math.pi**2]))[0]:.4f}"])
add(-G(3)/G(1.5), G(4)/G(2.5))   # RL derivatives of order 1.5 of x^2 and x^3
# sec04: characteristic roots, Hutchinson linearisation
add(math.exp(0.259171)); lam = lambertw(-1.4).real, lambertw(-1.4).imag; add(*lam)
add(math.exp(-lam[0]), math.cos(lam[1]), math.sin(lam[1])); add(2*math.pi/lam[1], math.exp(2*math.pi*lam[0]/lam[1]), nd=4)
V.extend(["1.990", "6.162", "10.315", "0.658", "0.684", "0.697", "0.712"])   # RK4 maxima, recomputed in check_hutchinson_peaks()
# sec05: Fredholm member found by the PINN
add(4*(0.587788 - 1))
# sec06: pantograph coefficients
c1 = -0.5; c2 = (-1 + 0.25)*c1/2; c3 = (-1 + 0.125)*c2/3; V.extend([f"{c2:.4f}", f"{-0.875:.3f}", f"{c3:.7f}"])
# sec07: iterative problem (B)
ye = lambda x: 0.5 + math.sin(2*x)/8; M = 0.5 - ye(0.5)/4
V.append("0.625"); add(ye(0.5), ye(0.625), M, math.cos(2)/4 - ye(0.625)/4, 0.25*(1 + M), 0.5 - M, 0.5 + M)
phi = lambda x: ye(x) - x; dphi = lambda x: math.cos(2*x)/4 - 1
x1 = 0.6 - phi(0.6)/dphi(0.6); x2 = x1 - phi(x1)/dphi(x1); add(phi(0.6), dphi(0.6), x1, x2)
# sec08: first-point errors, SOE term count, operation counts
add(1/G(1.5), 1/G(1.5) - G(1.5)); x0, x1 = math.log(1e-10)/0.5, math.log(4e5); V.extend([f"{x1:.4f}", f"{x1 - x0:.4f}"])
V.extend([f"{32000*31999/2:.2e}", f"{40*32000:.2e}"])
# solutions manual
add(G(3.5), G(4.5)); V.append(f"{0.1**2/4:.4f}")
def check_hutchinson_peaks():
    from dde_lib import rk4_dde
    t, y, _ = rk4_dde(lambda s, y, z: 1.4*y*(1 - z), lambda s: 0.5 + 0*s, 1.0, 40, 1e-3); e = y - 1
    pk = [i for i in range(1, len(e) - 1) if e[i] > e[i-1] and e[i] >= e[i+1] and e[i] > 0]
    got = [f"{t[i]:.3f}" for i in pk[:3]] + [f"{e[pk[k+1]]/e[pk[k]]:.3f}" for k in (0, 1, 2, len(pk) - 2)]
    want = ["1.990", "6.162", "10.315", "0.658", "0.684", "0.697", "0.712"]
    if got != want: print("Hutchinson peaks differ:", got); sys.exit(1)
check_hutchinson_peaks()
# ---- extract and check
pat = re.compile(r"(-?\d+\.\d+)\\times\s*10\^\{(-?\d+)\}|(-?\d+\.\d{3,})")
fails = n = 0
for m in pat.finditer(TEX):
    n += 1
    if m.group(1):
        mant, ex = m.group(1), int(m.group(2))
        cands = [f"{mant}e{ex:+03d}", f"{float(mant)*10**ex:.{max(0, len(mant.split('.')[1]) - ex)}f}"]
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
