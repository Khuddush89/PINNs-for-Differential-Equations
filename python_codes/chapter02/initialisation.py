# Program 2.16: spread of activations through a deep tanh network
import torch
torch.manual_seed(0); torch.set_default_dtype(torch.float64)

n, depth = 50, 10
x = torch.randn(1000, n)                          # 1000 random inputs
for name, std in [("N(0,1)", 1.0), ("Xavier", (2/(n + n))**0.5),
                  ("N(0,0.01^2)", 0.01)]:
    a, stds = x, []
    for l in range(depth):
        W = torch.randn(n, n)*std
        a = torch.tanh(a @ W.T); stds.append(a.std().item())
    print(f"{name:12s} std of layer 1, 5, 10 activations: "
          f"{stds[0]:.4f}, {stds[4]:.4f}, {stds[9]:.2e}")
