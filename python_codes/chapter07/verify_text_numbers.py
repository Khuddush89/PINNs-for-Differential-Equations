"""Machine check of the numbers quoted in the Chapter 7 text.
Every decimal number with three or more decimals (and every number
written as m x 10^k) in chapters/ch07/*.tex and the Chapter 7 solutions
must occur either in a program output (numerical_results/chapter07/*.txt)
or in the list of values recomputed independently below.
Run:  python3 verify_text_numbers.py   (exit code 1 if any check fails)"""
import glob, math, re, sys
import numpy as np

TEX = ""
for f in sorted(glob.glob("../../chapters/ch07/*.tex")) + glob.glob("../../solutions_manual/solutions_ch07_src.tex"):
    TEX += "\n".join(l.split("%")[0] if not l.lstrip().startswith("\\program") else ""
                     for l in open(f).read().split("\n"))
OUT = " ".join(open(f).read() for f in glob.glob("../../numerical_results/chapter07/*.txt")
               if not f.endswith("verify_text_numbers.txt"))

pi = math.pi; e = math.exp
V = []
# Follow the rows of the additional exercise record in the printed order.
with open("../../projects/ex7_39.txt") as stream:
    project = stream.read().splitlines()
measurements = [row.split()[-3:] for row in project[:2]]
measurements.extend(row.split()[2:5] for row in project if row.startswith("PINN "))
if len(measurements) != 5:
    raise ValueError("Incomplete data for Exercise 7.39.")
V.extend(f"{float(x):.5f}" for row in measurements for x in row)
def add(*vals, nd=6):
    for v in vals: V.append(f"{v:.{nd}f}")
def sci(*vals, nd=3):
    for v in vals: V.append(f"{v:.{nd}e}")
# ---- independently recomputed values (hand computations in the text)
# sec01: best measurement time, standard error factor
add(0.5*e(-1)); V.append(f"{1/(0.5*e(-1)):.2f}")
add(0.4 - 0.393704, math.pi**2); V.extend([f"{(2.5/2)**2:.4f}"])
# sec02: RAD probabilities, layer width and curvature, loss scales
V.extend(["0.1875", "0.3125", "0.125", "0.375"])
add(2*math.atanh(0.9)/40, 1/31); V.append(f"{3200*2/(3*math.sqrt(3)):.2f}"); V.append(f"{(4*pi)**4/2:.2f}")
# sec06: implicit Euler sensitivity
add(-0.1/1.21, nd=7); add(-0.1*e(-0.1), nd=7)
add(-0.5*math.sin(1))
# sec07: FNO break-even (timings of fno.txt)
V.append(f"{34.0/(0.339/50 - 0.003/50):.0f}")
V.extend([f"{(3 - 5**0.5)/2:.3f}", f"{0.339/50:.2e}"])
# sec08: SIR peak, beam deflection, approximate correlation from rounded s.e.
add(1 - 0.4*(1 + math.log(2.5*0.99))); V.extend([f"{0.5*0.99 - 0.2:.3f}", f"{2.5*0.99:.3f}", "1.001", "2.001"]); V.append(f"{5/768:.6f}")
V.append(f"{(0.0087**2 + 0.0062**2 - 0.0026**2)/2/(0.0087*0.0062):.3f}")
# sec09: stability bound
V.append(f"{0.01/8:.5f}")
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
