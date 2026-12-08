# Program 2.13: stochastic gradient descent (batch size 1) for y = w x
import numpy as np

x = np.array([1.0, 2.0, 3.0]); y = np.array([2.0, 3.9, 6.2])
w, eta = 0.0, 0.05
print(f"least-squares solution w* = {np.sum(x*y)/np.sum(x*x):.6f}")
for epoch in range(1, 4):
    for xi, yi in zip(x, y):                      # one sample per step
        g = (w*xi - yi)*xi                        # d/dw of (w x - y)^2/2
        w -= eta*g
    L = 0.5*np.mean((w*x - y)**2)
    print(f"epoch {epoch}: w = {w:.6f},  loss = {L:.6f}")
