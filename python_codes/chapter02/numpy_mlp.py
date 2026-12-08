# Program 2.17: a 1-20-1 tanh network trained from scratch in NumPy
# (backpropagation + Adam) to fit f(x) = sin(pi x) on [-1, 1]
import numpy as np

def train(n_hidden=20, iters=5000, eta=0.01, seed=0, log=True):
    rng = np.random.default_rng(seed)
    X = np.linspace(-1, 1, 41)[None, :]           # inputs, shape 1 x N
    Y = np.sin(np.pi*X)
    P = {"W1": rng.normal(0, 1.0, (n_hidden, 1)), "b1": np.zeros((n_hidden, 1)),
         "W2": rng.normal(0, (1/n_hidden)**0.5, (1, n_hidden)),
         "b2": np.zeros((1, 1))}
    M = {k: np.zeros_like(v) for k, v in P.items()}
    V = {k: np.zeros_like(v) for k, v in P.items()}
    N, history = X.shape[1], []
    for k in range(1, iters + 1):
        A1 = np.tanh(P["W1"] @ X + P["b1"])       # forward
        Yh = P["W2"] @ A1 + P["b2"]
        R = Yh - Y; loss = np.mean(R**2); history.append(loss)
        D2 = 2*R/N                                # backward
        D1 = (P["W2"].T @ D2)*(1 - A1**2)
        G = {"W2": D2 @ A1.T, "b2": D2.sum(1, keepdims=True),
             "W1": D1 @ X.T, "b1": D1.sum(1, keepdims=True)}
        for p in P:                               # Adam update
            M[p] = 0.9*M[p] + 0.1*G[p]; V[p] = 0.999*V[p] + 0.001*G[p]**2
            P[p] -= eta*(M[p]/(1 - 0.9**k))/(np.sqrt(V[p]/(1 - 0.999**k)) + 1e-8)
        if log and k in (1, 10, 100, 1000, 5000):
            print(f"iteration {k:5d}: mean squared error = {loss:.4e}")
    return P, history

if __name__ == "__main__":
    P, _ = train()
    xt = np.linspace(-1, 1, 1001)[None, :]
    yt = P["W2"] @ np.tanh(P["W1"] @ xt + P["b1"]) + P["b2"]
    print(f"max |N(x) - sin(pi x)| on 1001 test points = "
          f"{np.max(np.abs(yt - np.sin(np.pi*xt))):.4e}")
