"""Check specific published comparisons against the two paired output files."""
from pathlib import Path
import re

root = Path(__file__).resolve().parents[1]/"numerical_results"
def check(condition,message):
    if not condition:
        raise ValueError(message)
for prefix,expected_boundary,expected_coeff in [
        ("",1.472e-8,4.804e-2),("cpu_repeat_",5.959e-4,8.443e-2)]:
    log = (root/"chapter03"/(prefix+"grad_balance.txt")).read_text()
    results = re.findall(r"at boundary = ([0-9.e+-]+), max error = ([0-9.e+-]+)",log)
    check(len(results)==3,"Expected fixed, uncapped and capped measurements.")
    fixed, adaptive, capped = [(float(a),float(b)) for a,b in results]
    check(adaptive[0]==expected_boundary and capped[1]<fixed[1]<adaptive[1],
          "Check Program 3.6 errors and weight ordering.")
    log = (root/"chapter07"/(prefix+"inv_coeff.txt")).read_text().splitlines()
    pos = next(i for i,s in enumerate(log) if s.split()[:2]==["0.010","PINN"])
    data = log[pos].split()
    ls = log[pos+1].split()
    check(ls[0]=="OLS-FD" and float(data[2])==expected_coeff and float(ls[1])==6.006e-2,
          "Check Program 7.4 at 1% noise away from the midpoint.")
    check(float(data[3])>float(ls[2]),"Check near-midpoint errors.")
    print(prefix or "original", "3.6 boundary",adaptive[0],"7.4 PINN",data[2],"OLS-FD",ls[1])
