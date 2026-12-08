# Program 2.7: checking backpropagation with central differences
import numpy as np

x = np.array([1.0, 0.5]); t = 1.0
params = {"W1": np.array([[0.5, -0.4], [0.3, 0.8]]),
          "b1": np.array([0.1, -0.2]),
          "W2": np.array([[1.2, -0.7]]), "b2": np.array([0.05])}

def loss(p):
    a1 = np.tanh(p["W1"] @ x + p["b1"])
    return 0.5*((p["W2"] @ a1 + p["b2"])[0] - t)**2

h = 1e-5
print("parameter      finite difference")
for name, P in params.items():
    for idx in np.ndindex(P.shape):
        old = P[idx]
        P[idx] = old + h; Lp = loss(params)
        P[idx] = old - h; Lm = loss(params)
        P[idx] = old
        print(f"{name}{list(idx)!s:8s}  {(Lp - Lm)/(2*h): .10f}")
