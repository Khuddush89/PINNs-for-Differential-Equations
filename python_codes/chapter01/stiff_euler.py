# Program 1.3: explicit versus implicit Euler for y' = -50 y
import numpy as np

lam, h, N = -50.0, 0.05, 6
y_exp, y_imp = 1.0, 1.0
print(" n   x_n    explicit     implicit     exact")
for n in range(1, N + 1):
    y_exp = (1 + h*lam)*y_exp      # forward Euler
    y_imp = y_imp/(1 - h*lam)      # backward Euler
    x = n*h
    print(f"{n:2d}  {x:.2f}  {y_exp:10.4f}  {y_imp:11.4e}"
          f"  {np.exp(lam*x):11.4e}")
