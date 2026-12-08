# Program 2.1: Rosenblatt's perceptron learning rule for the AND gate
import numpy as np

X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)
y = np.array([0, 0, 0, 1], dtype=float)          # AND truth table
w, b, eta = np.zeros(2), 0.0, 1.0
step = lambda z: 1.0 if z > 0 else 0.0           # Heaviside H(z)

for epoch in range(1, 10):
    errors = 0
    for xi, ti in zip(X, y):
        out = step(w @ xi + b)
        if out != ti:                            # update only on mistakes
            w += eta*(ti - out)*xi
            b += eta*(ti - out)
            errors += 1
    print(f"epoch {epoch}: w = {w}, b = {b:4.1f}, mistakes = {errors}")
    if errors == 0:
        break
print("outputs:", [step(w @ xi + b) for xi in X])
