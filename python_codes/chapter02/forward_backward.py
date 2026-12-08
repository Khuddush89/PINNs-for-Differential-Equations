# Program 2.5: forward and backward propagation for a 2-2-1 network
import numpy as np

x = np.array([1.0, 0.5]); t = 1.0                # input and target
W1 = np.array([[0.5, -0.4], [0.3, 0.8]]); b1 = np.array([0.1, -0.2])
W2 = np.array([[1.2, -0.7]]);             b2 = np.array([0.05])

# forward pass: tanh hidden layer, linear output, L = (y - t)^2 / 2
z1 = W1 @ x + b1;  a1 = np.tanh(z1)
z2 = W2 @ a1 + b2; yhat = z2[0]
L = 0.5*(yhat - t)**2
print("z1 =", z1.round(6), " a1 =", a1.round(6))
print(f"yhat = {yhat:.6f},  L = {L:.6f}")

# backward pass
d2 = np.array([yhat - t])                        # dL/dz2
gW2 = np.outer(d2, a1); gb2 = d2
d1 = (W2.T @ d2)*(1 - a1**2)                     # dL/dz1
gW1 = np.outer(d1, x);  gb1 = d1
print("delta2 =", d2.round(6), " delta1 =", d1.round(6))
print("dL/dW2 =", gW2.round(6), " dL/db2 =", gb2.round(6))
print("dL/dW1 =\n", gW1.round(6), "\ndL/db1 =", gb1.round(6))

# one gradient-descent step with eta = 0.1
eta = 0.1
W1n, b1n, W2n, b2n = W1 - eta*gW1, b1 - eta*gb1, W2 - eta*gW2, b2 - eta*gb2
yn = (W2n @ np.tanh(W1n @ x + b1n) + b2n)[0]
print(f"after one step: yhat = {yn:.6f},  L = {0.5*(yn - t)**2:.6f}")
