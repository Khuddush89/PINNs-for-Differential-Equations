"""Machine check of the numbers quoted in the Chapter 5 text.
Every decimal number with three or more decimals (and every number
written as m x 10^k) in chapters/ch05/*.tex and the Chapter 5 solutions
must occur either in a program output (numerical_results/chapter05/*.txt)
or in the list of values recomputed independently below.
Run:  python3 verify_text_numbers.py   (exit code 1 if any check fails)"""
import glob, math, re, sys, subprocess
from pathlib import Path
import numpy as np

TEX = ""
for f in sorted(glob.glob("../../chapters/ch05/*.tex")) + ["../../solutions_manual/solutions_ch05_src.tex"]:
    TEX += "\n".join(l.split("%")[0] if not l.lstrip().startswith("\\program") else ""
                     for l in open(f).read().split("\n"))
OUT = " ".join(open(f).read() for f in glob.glob("../../numerical_results/chapter05/*.txt")
               if not f.endswith("verify_text_numbers.txt"))

# Recompute the common-grid comparisons from the archived data.
project_root = Path(__file__).resolve().parents[2]
metric_script = project_root / "projects" / "compare_chapter05_metrics.py"
metric_record = project_root / "projects" / "compare_chapter05_metrics.txt"
# The standalone repository keeps these two files in scripts/ and docs/.
if not metric_script.exists():
    metric_script = project_root / "scripts" / "compare_chapter05_metrics.py"
    metric_record = project_root / "docs" / "chapter05_metric_comparisons.txt"
metric_result = subprocess.run([sys.executable, str(metric_script)],
                               check=True, capture_output=True, text=True)
if metric_result.stdout != metric_record.read_text():
    raise RuntimeError("Chapter 5 metric comparison record differs from recomputation")
OUT += " " + metric_result.stdout
print("Chapter 5 common-grid comparisons recomputed; archived record matched")

pi = math.pi; e = math.exp
V = []
def add(*vals, nd=6):
    for v in vals: V.append(f"{v:.{nd}f}")
def sci(*vals, nd=3):
    for v in vals: V.append(f"{v:.{nd}e}")
# ---- independently recomputed values (hand computations in the text)
# Section 5.1: hand residual of the trial function
add(16 - 2*pi**2, 12 - pi**2, pi**2, 2*pi**2*0.75)
V.extend([f"{0.25*0.75:.4f}", f"{2*0.25*0.75:.3f}"])
# Section 5.2: five-point stencil by hand, Ritz example, Peclet oscillation
add(pi**2/12, pi**2/12 - 0.75, 1.25/16, (15/11)/16, 15/11, 4*pi**2, 2*pi**2*0.5*1.25, 2*pi**2*0.5*1.25 - pi**2/2)
add(pi**2/2)
s = 0.0
for m in range(1, 2000, 2):
    for n in range(1, 2000, 2):
        s += 16/(pi**4*m*n*(m*m + n*n))*(-1)**((m - 1)//2 + (n - 1)//2)
add(s); V.extend([f"{1.25/16 - s:.4f}", f"{(15/11)/16 - s:.4f}"])
P = (1/32)/(2*0.01); add(P, nd=4); add((1 + P)/(1 - P))
add(math.sin(pi/4))
# Section 5.3: heat series, FTCS, Crank-Nicolson amplification factors
add(e(-0.2*pi**2), 16*pi**2); sci(e(-3.2*pi**2))
rho = (0.2/834)/(1/50)**2; g = 1 - 4*rho*math.sin(0.49*pi)**2; add(rho, g, -g)
V.append(f"{834*math.log10(-g):.2f}")
h = 1/50; k = 0.004; rho = k/h**2
for m in (1, 4, 49):
    s2 = math.sin(m*pi*h/2)**2; add((1 - 2*rho*s2)/(1 + 2*rho*s2), e(-(m*pi)**2*k))
add(((1 - 2*rho*math.sin(pi*h/2)**2)/(1 + 2*rho*math.sin(pi*h/2)**2))**50, e(-0.2*pi**2), nd=7)
# Section 5.4: upwind modified equation (numerical diffusion)
hh = 2*pi/200; add(hh)
for b in (1, 10, 30):
    nt = math.ceil(b*200/(2*pi)/0.8); c = b/nt/hh; D_ = b*hh*(1 - c)/2; add(c, D_)
add(e(1)); add(30/(2*pi), nd=2)
# Section 5.5: inverse heat by hand, leapfrog discrete frequencies, separation, L-shape rates
add(0.2*pi**2, -math.log(0.138911)/pi**2)
for m in (1, 3):
    w = 2/0.01*math.asin(0.5*math.sin(m*pi*0.02/2)); add(w); sci(m*pi - w)
sci(0.25*(3*pi - 2/0.01*math.asin(0.5*math.sin(3*pi*0.02/2)))**2, nd=2)
add(math.sinh(pi/2), math.sinh(pi), math.sinh(pi/2)/math.sinh(pi))
for m in (1, 5, 10): add(e(m*m*pi**2*0.1)); sci(e(m*m*pi**2*0.1), nd=6)
a = [2.011e-02, 1.303e-02, 8.298e-03, 5.249e-03]; b = [9.355e-03, 4.203e-03, 1.702e-03, 6.831e-04]
for i in range(3):
    add(a[i]/a[i + 1], b[i]/b[i + 1], nd=3); add(math.log2(b[i]/b[i + 1]), nd=2)
add(2**(2/3), 2**(4/3), nd=3)
# Section 5.6: Burgers breaking time, shock slope, Peclet numbers
nu = 0.01/pi; add(1/pi, 1/(2*nu), 2*nu); add(1/(2*nu), nd=2)
add((2/400)/nu, (2/200)/nu, nd=2); add((2/800)/nu, nd=3)
# Section 5.7: soliton mass
add(math.tanh(7) + math.tanh(5))
# Section 5.8: Kovasznay
add(math.sqrt(100 + 4*pi**2), 10 - math.sqrt(100 + 4*pi**2))
# Section 5.9: grid sizes
sci(15**8, 15**16, nd=2)
# Interface problem: max |phi|
add(8/6/(2*math.sqrt(3)), nd=3)
add(1/math.sqrt(5), nd=3)
# Free Schroedinger packet: CN error ratios, peak modulus, loss of the faulty first version
add(2.355e-3/5.892e-4, 5.892e-4/1.474e-4, nd=2); add(5**-0.25, nd=3); V.append("6.4e-08")
# Leapfrog growth factor (sec05), concentration example and Fisher wave speed (sec09)
r = 1.42 + math.sqrt(1.42**2 - 1); add(r); sci(r**10, r**100, nd=1)
v = 0.5 - 4/pi**2; add(2/pi, v, math.sqrt(v/2), math.sqrt(v/16), 5/math.sqrt(6), math.sqrt(6))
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
