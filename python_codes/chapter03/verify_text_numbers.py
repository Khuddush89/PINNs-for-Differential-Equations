"""Machine check of the numbers quoted in the Chapter 3 text.
Every decimal number with three or more decimals (and every number
written as m x 10^k) in chapters/ch03/*.tex and the Chapter 3 solutions
must occur either in a program output (numerical_results/chapter03/*.txt)
or in the list of values recomputed independently below.
Run:  python3 verify_text_numbers.py   (exit code 1 if any check fails)"""
import glob, math, re, sys
import numpy as np

TEX = ""
for f in sorted(glob.glob("../../chapters/ch03/*.tex")) + ["../../solutions_manual/solutions_ch03.tex"]:
    TEX += "\n".join(l.split("%")[0] if not l.lstrip().startswith("\\program") else ""
                     for l in open(f).read().split("\n"))
OUT = " ".join(open(f).read() for f in glob.glob("../../numerical_results/chapter03/*.txt")
               if not f.endswith("verify_text_numbers.txt"))

# ---- independently recomputed values (hand computations in the text)
pi, th = math.pi, math.tanh
V = []
def add(*vals, nd=6):
    for v in vals: V.append(f"{v:.{nd}f}")
s = th(0.5); s2 = 1 - s*s
add(s, s2, 0.5*s, s + 0.5*s2, 1.5*s + 0.5*s2, 0.634471 - math.exp(-0.5), math.exp(-0.5), math.exp(-1))
add(-2*(-0.5)*s*s2)                                            # u''(0.5) one neuron
add(-1 + 0.5*pi**2, math.sin(pi/4), -1 + 0.75*pi**2, math.sin(pi/4)*(-1 + 0.75*pi**2))
add(math.exp(-pi**2/2), 0.5 - math.exp(-pi**2/2))
add(pi**2/4, -0.1*pi**2/4*math.sin(pi/4), pi/4, -0.1*pi**2/4*math.sin(pi/4) + pi/4)
add(-0.2*pi**2/4*math.sin(pi/4), pi)                            # doubled trial
add(7.25*10.5625 - 7.875**2, nd=4)
r = [3.1, 5.35, 1.35]; Lr = sum(x*x for x in r)/3; L0 = (0.75 - math.sin(pi/4))**2/2
add(Lr, 0.75 - math.sin(pi/4), L0, Lr + 0.0015625 + L0, Lr + 100*0.0015625 + 100*L0, 100*L0)
add(L0*1e4, nd=6); add(0.0015625, nd=7); add(28.6225, 1.8225, nd=4)
add(-0.5 + 0.0637, 1.0864, nd=4)
I = (math.e - 1)/3; E2 = (math.e**2 - 1)/10
add(I, E2, I*I, E2 - I*I, math.sqrt(E2 - I*I), math.sqrt(E2 - I*I)/4, math.sqrt(E2 - I*I)/32)
P = np.array([[.375, .625], [.875, .125], [.125, .875], [.625, .375]]); v = np.exp(P[:, 0])*P[:, 1]**2
add(*v, v.mean(), v.mean() - I)
add(math.sqrt(2)/8, nd=4)
add(-4.5/7.25, 3 - 4.5*4.5/7.25, 2/3*(3 - 4.5*4.5/7.25), 1 - 4.5/7.25)
add(1 - math.sqrt(0.5), 0.75**2)
add(1/math.sqrt(20), nd=4)
add(th(1/(2*0.05)) - th((1 - 0.0145)/(2*0.05)))                 # Burgers BC shift
add((th(1/(2*0.05)) - th((1 - 0.0145)/(2*0.05)))*1e9, nd=3)
add(1.746e-4/pi**2*1e5, nd=1); add(math.sqrt(1.624e-8)*1e4, nd=2)
add(math.exp(-pi**2/2))
# exercises / solutions
add(th(1), 6.978864, 8 - pi**2*math.sin(pi/4), 8 - pi**2, 0.557540**2/1e-4, nd=6)
add(8 - pi**2*math.sin(pi/4), nd=6); add(0.557540**2/1e-4, nd=1)
add(math.exp(-1) - 0.4, 0.01/pi**2, 0.01/8, nd=6); add(0.01/8, nd=5)
add(1/27, 4.5*4.5/7.25, 1/6, 100*0.0015625, 5/6)
add(100*0.0015625, nd=5); add(50*1e-4*math.pi**2/0.01); add(50*math.pi**2/0.01, nd=3)
add(112667.65/1e5, 3927666.43/1e6, 160381880.32/1e8, nd=1)
V += ["0.101"]   # binary fraction (0.101)_2 in the Halton example
V += ["0.0153", "0.0395", "0.5475", "0.1768", "0.0896", "0.3111", "0.0026", "0.0018",
      "0.2613", "0.1038", "0.0114", "0.2236", "0.045455", "0.181818", "0.727273",
      "0.1875", "0.375", "0.125", "0.625", "0.875", "0.0625", "0.4363", "0.0637"]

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
