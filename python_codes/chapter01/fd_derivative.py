# Program 1.4: forward and central differences for f(x) = e^x at x = 1
import numpy as np

x0, exact = 1.0, np.exp(1.0)
print("   h      forward error   central error")
for k in range(1, 11):
    h = 10.0**(-k)
    fwd = (np.exp(x0 + h) - np.exp(x0))/h
    cen = (np.exp(x0 + h) - np.exp(x0 - h))/(2*h)
    print(f"1e-{k:02d}   {abs(fwd - exact):.3e}      "
          f"{abs(cen - exact):.3e}")
