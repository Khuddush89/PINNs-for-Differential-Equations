"""Recompute the numbers quoted in the prose and tables of Chapter 1
and check that each formatted value occurs in the LaTeX source.
Run:  python3 verify_text_numbers.py   (exit code 1 if any check fails)"""
import glob, re, sys
import numpy as np
from math import e, exp, sinh, sqrt, log, log2, cos, sin, pi
from one_step_methods import euler_step, heun_step, rk4_step, solve
from fd_bvp import fd_solve

TEX = "".join(open(f).read() for f in sorted(glob.glob("../../chapters/ch01/*.tex")))
fails = 0
def check(label, s):
    global fails
    ok = s in TEX
    fails += not ok
    print(f"{'ok ' if ok else 'MISSING'}  {label:38s} {s}")

f = lambda x, y: x + y
ex = lambda x: 2*np.exp(x) - x - 1
check("y(0.5)", f"{ex(0.5):.8f}"); check("y(1)", f"{ex(1.0):.8f}")
# Picard
check("phi2(0.5)", f"{1 + .5 + .25 + .5**3/6:.8f}")
check("phi3(0.5)", f"{1 + .5 + .25 + .5**3/3 + .5**4/24:.8f}")
# Euler / Heun / RK4 tables
for name, step, fmt in [("Euler", euler_step, "{:.5f}"), ("Heun", heun_step, "{:.8f}"),
                        ("RK4", rk4_step, "{:.8f}")]:
    xs, ys = solve(step, f, 0.0, 1.0, 0.1, 5)
    for x, y in zip(xs[1:], ys[1:]):
        check(f"{name} y({x:.1f})", fmt.format(y))
        check(f"exact y({x:.1f})", f"{ex(x):.8f}")
    nd = 2 if name == "RK4" else 3
    check(f"{name} err(0.5)", f"{abs(ys[-1]-ex(0.5)):.{nd}e}".split("e")[0])
# oscillator
u = np.array([1.0, 0.0]); F = lambda u: np.array([u[1], -u[0]]); h = 0.1
k1 = F(u); k2 = F(u + h/2*k1); k3 = F(u + h/2*k2); k4 = F(u + h*k3)
u1 = u + h/6*(k1 + 2*k2 + 2*k3 + k4)
check("osc y1", f"{u1[0]:.8f}"); check("osc v1", f"{u1[1]:.8f}"); check("-sin0.1", f"{-sin(0.1):.8f}")
# finite differences
check("fwd h=0.1", f"{(exp(1.1)-e)/0.1:.9f}"); check("cen h=0.1", f"{(exp(1.1)-exp(0.9))/0.2:.9f}")
x, y = fd_solve(4)
for xi, yi in zip(x, y):
    check(f"FD y({xi})", f"{yi:.6f}"); check(f"FD exact({xi})", f"{2*sinh(xi)/sinh(1)-xi:.6f}")
check("shoot s", f"{(1-(sinh(1)-1))/sinh(1):.8f}")
# heat
r = 0.4; u0 = np.sin(np.pi*np.linspace(0, 1, 5)); uu = u0.copy()
for n in range(2):
    un = uu.copy(); un[1:-1] = r*uu[:-2] + (1-2*r)*uu[1:-1] + r*uu[2:]; uu = un
    check(f"heat u1^{n+1}", f"{uu[1]:.6f}"); check(f"heat u2^{n+1}", f"{uu[2]:.6f}")
check("heat exact", f"{exp(-pi**2*0.05)*sin(pi/4):.6f}")
# approximation
check("L2 norm", f"{1/sqrt(30):.6f}"); check("P2(5)", "2.266667"); check("sqrt5", f"{sqrt(5):.6f}")
c0, c1, c2 = sinh(1), 3/e, 2.5*(e - 7/e)
for c in (c0, c1, c2, c0 - c2/2, 1.5*c2): check("Legendre coef", f"{c:.6f}")
# optimisation
p = np.array([2.0, 1.0])
for k in range(6):
    p = p - 0.15*np.array([2*p[0], 10*p[1]]); check(f"GD f_{k+1}", f"{p[0]**2+5*p[1]**2:.6f}"[:8])
xk = 2.0
for k in range(3):
    xk = xk - (xk**3 - 2*xk - 5)/(3*xk**2 - 2)
check("Newton x2", "2.094568121"); check("Newton x3", f"{xk:.9f}")
# Exercise 1.27: verify the objective decrease in its own question/answer.
# A chapter-wide token match would not detect a wrong initial value here.
exercise_source = open("../../chapters/ch01/sec09_summary_exercises.tex").read()
question_27 = re.findall(r"\\begin\{exercise\}(.*?)\\end\{exercise\}",
                         exercise_source, re.S)[26]
manual_source = open("../../solutions_manual/solutions_ch01.tex").read()
answer_27 = re.search(r"\\sol\{27\}(.*?)(?=\\sol\{|\Z)",
                      manual_source, re.S).group(1)
start_27 = np.array([4.0, 1.0]); hessian_27 = np.diag([2.0, 8.0])
gradient_27 = hessian_27 @ start_27
step_27 = (gradient_27 @ gradient_27) / (gradient_27 @ hessian_27 @ gradient_27)
end_27 = start_27 - step_27 * gradient_27
initial_27 = start_27[0]**2 + 4*start_27[1]**2
parts_27 = (end_27[0]**2, 4*end_27[1]**2)
final_27 = sum(parts_27)
hint_27 = re.search(r"\$f\$:\s*\$([\d.]+)\\to\s*([\d.]+)\$", question_27)
manual_27 = re.search(r"falls from\s*\$([\d.]+)\$\s*to\s*"
                      r"\$([\d.]+)\s*\+\s*([\d.]+)\s*=\s*([\d.]+)\$", answer_27)
for label, match, expected in (
        ("Exercise 1.27 question objective", hint_27, (initial_27, final_27)),
        ("Exercise 1.27 manual objective", manual_27,
         (initial_27, *parts_27, final_27))):
    observed = tuple(map(float, match.groups())) if match else ()
    ok = len(observed) == len(expected) and np.allclose(observed, expected,
                                                      rtol=0, atol=1e-12)
    fails += not ok
    print(f"{'ok ' if ok else 'MISSING'}  {label:38s} {observed}; expected {expected}")

# error analysis
yE = solve(euler_step, f, 0.0, 1.0, 0.1, 10)[1][-1]; yE2 = solve(euler_step, f, 0.0, 1.0, 0.05, 20)[1][-1]
check("Euler y10", f"{yE:.8f}"); check("Euler bound", f"{0.1*e*(e-1):.4f}")
check("Richardson", f"{2*yE2 - yE:.8f}"); check("Richardson err", f"{abs(2*yE2-yE-(2*e-2)):.3e}".split("e")[0])
z = -2.5; check("R_RK4(-2.5)", f"{1+z+z*z/2+z**3/6+z**4/24:.6f}")
# collocation
xc = np.linspace(0, 1, 5); M = np.column_stack([1 + xc, 2*xc + xc**2])
ab = np.linalg.solve(M.T @ M, -M.T @ np.ones(5))
check("colloc a", f"{ab[0]:.6f}"); check("colloc b", f"{ab[1]:.6f}"); check("colloc y(1)", f"{1+ab.sum():.6f}")
print(f"\n{fails} missing value(s)")
sys.exit(1 if fails else 0)
