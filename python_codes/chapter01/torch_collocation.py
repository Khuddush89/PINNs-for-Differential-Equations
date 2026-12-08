# Program 1.11: residual minimisation with PyTorch automatic differentiation
# Trial solution y(x) = 1 + a x + b x^2 for y' + y = 0, y(0) = 1.
import torch
torch.set_default_dtype(torch.float64)

x = torch.linspace(0.0, 1.0, 5, requires_grad=True)  # collocation pts
theta = torch.zeros(2, requires_grad=True)             # (a, b)
opt = torch.optim.SGD([theta], lr=0.02)

for it in range(2001):
    y = 1 + theta[0]*x + theta[1]*x**2
    dy = torch.autograd.grad(y.sum(), x, create_graph=True)[0]
    loss = torch.sum((dy + y)**2)                  # residual loss
    if it in (0, 50, 100, 200, 500, 1000, 2000):
        print(f"iter {it:4d}  loss = {loss.item():.6e}  "
              f"a = {theta[0].item(): .6f}  b = {theta[1].item(): .6f}")
    opt.zero_grad(); loss.backward(); opt.step()

a, b = theta.tolist()
print(f"y(1) = {1 + a + b:.6f},  exact y(1) = {torch.exp(torch.tensor(-1.0)).item():.6f}")
