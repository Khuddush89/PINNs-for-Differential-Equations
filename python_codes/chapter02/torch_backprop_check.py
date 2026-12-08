# Program 2.6: the same gradients computed by PyTorch autograd
import torch
torch.set_default_dtype(torch.float64)

x = torch.tensor([1.0, 0.5]); t = torch.tensor(1.0)
W1 = torch.tensor([[0.5, -0.4], [0.3, 0.8]], requires_grad=True)
b1 = torch.tensor([0.1, -0.2], requires_grad=True)
W2 = torch.tensor([[1.2, -0.7]], requires_grad=True)
b2 = torch.tensor([0.05], requires_grad=True)

yhat = (W2 @ torch.tanh(W1 @ x + b1) + b2).squeeze()
L = 0.5*(yhat - t)**2
L.backward()                                     # reverse-mode AD
for name, p in [("W1", W1), ("b1", b1), ("W2", W2), ("b2", b2)]:
    print(f"dL/d{name} =", p.grad.numpy().round(6).tolist())
