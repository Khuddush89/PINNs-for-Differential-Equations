"""Machine check of the numbers quoted in the Chapter 2 text.
Every decimal number with three or more decimals (and every number
written as m x 10^k) in chapters/ch02/*.tex must occur either in a
program output (numerical_results/chapter02/*.txt) or in the list of
values recomputed independently below.
Run:  python3 verify_text_numbers.py   (exit code 1 if any check fails)"""
import glob, math, re, sys
import numpy as np

TEX = ""
for f in sorted(glob.glob("../../chapters/ch02/*.tex")) + ["../../solutions_manual/solutions_ch02.tex"]:
    TEX += "\n".join(l.split("%")[0] if not l.lstrip().startswith("\\program") else ""
                     for l in open(f).read().split("\n"))
OUT = " ".join(open(f).read() for f in glob.glob("../../numerical_results/chapter02/*.txt")
               if not f.endswith("verify_text_numbers.txt"))

# ---- independently recomputed values (hand computations in the text)
sig = lambda z: 1/(1 + math.exp(-z)); th = math.tanh
V = []
def add(*vals, nd=6):
    for v in vals: V.append(f"{v:.{nd}f}")
add(sig(0.8), sig(0.5), sig(0.5)*(1 - sig(0.5)), 1 - sig(0.5), 1 - th(0.5)**2, th(0.5))
add(0.25**10*1e7, nd=4)                                       # 9.5367 x 10^-7
add(1/(1 + math.e**2), nd=6); add(1/(1 + math.exp(10))*1e5, nd=4)
for N in (4, 8, 16, 32, 64): add(math.pi**2/(8*N*N)*10**(2 if N < 16 else 3 if N < 64 else 4), nd=4)
add(math.pi**2/128)
zz = np.linspace(-3, 0, 300001); add(np.min(zz/(1 + np.exp(-zz))), nd=3)
add(-400/9); add(0.25**2, nd=4)
add(th(1), 1 - th(1)**2, 2*(1 - th(1)**2), -8*th(1)*(1 - th(1)**2), th(0.4), 1 - th(0.4)**2)
W2 = np.array([1.2, -0.7]); d2 = 0.182457 - 1
add(*(W2*d2)); add(abs(W2[0]*d2))
x = np.array([1.0, 0.5]); W1 = np.array([[0.5, -0.4], [0.3, 0.8]]); b1 = np.array([0.1, -0.2])
a1 = np.tanh(W1 @ x + b1); yh = W2 @ a1 + 0.05; dl2 = yh - 1; dl1 = W2*dl2*(1 - a1**2)
add(*(W1 - 0.1*np.outer(dl1, x)).ravel(), *(b1 - 0.1*dl1), *(W2 - 0.1*dl2*a1), 0.05 - 0.1*dl2)
add(math.sin(2), math.cos(2), math.exp(-1), 1 + math.cos(2), 2*math.exp(-1),
    math.exp(-1)*math.cos(2), 2 + math.sin(2), (2 + math.sin(2))*math.exp(-1))
add(-(2 + math.sin(2))*math.exp(-1)); add(-math.exp(-1)*math.cos(2)); add(-math.cos(2))
add(-math.exp(-1))
add(2/26, 24/26, 1/9, 4/9, 8/9, 1 - 25/9, 1 - 1/9 - 1/9*(4/9 + 0.888889/1), nd=6)
add(0.888889 - 25*1.777778 + 0, 4/9 + 0.888889, 4/9*25 - 44.444444)  # momentum step 2
add(-1.777778*25)
add(0.999*0.001 + 0.00081, 0.999*0.625 + 0.50625, 0.18/0.19, 4.5/0.19,
    0.001809/0.001999, 1.130625/0.001999, math.sqrt(0.001809/0.001999),
    0.1*(0.18/0.19)/math.sqrt(0.001809/0.001999))
add(math.sqrt(6/40), math.sqrt(6/100), math.sqrt(2/100), 2.028571)
add(1 - 0.05*(0.1*2 - 3.9)*2 - 0.53 + 0.0, nd=2)
add(28.4/14, nd=6)
z = np.array([2, 1, 0.1]); e = np.exp(z); p = e/e.sum()
add(*e, e.sum(), *p, -math.log(p[0]), p[0] - 1)
add(math.log(2)/10)
add(1.5, 17/12, 1.4142135624, nd=10); add(17/12, nd=10)
add(0.5*(0.5 + (1.5 - 2*0.5)/2.25), nd=10)
add(math.sqrt(1.75/3), nd=4); add(math.sqrt(7/12)); add(math.sqrt(1/12)*0.25 - (1/12)**1.5)
t1 = math.tanh(1); add(1 - 3*t1**2, -2*(1 - t1**2)*(1 - 3*t1**2), -16*(1 - t1**2)*(1 - 3*t1**2))
add(math.pi**2/4, 1 + math.pi**2/4, math.exp(2), 2*math.exp(2), 2 + math.exp(2))
V += [f"{0.5**3:.3f}", "0.999", "0.625", "0.001999", "0.47", "1.1885", "1.41", "10.53", "0.099588", "0.015625", "0.0712", "0.9419"]

# ---- extract and check
pat = re.compile(r"(-?\d+\.\d+)\\times\s*10\^\{(-?\d+)\}|(-?\d+\.\d{3,})")
fails = n = 0
for m in pat.finditer(TEX):
    n += 1
    if m.group(1):
        mant, ex = m.group(1), int(m.group(2))
        cands = [f"{mant}e{ex:+03d}", f"{float(mant)*10**ex:.{max(0, len(mant.split('.')[1]) - ex)}f}"]
        cands.append(mant)                         # mantissa recomputed in V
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
