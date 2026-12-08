# Program 2.11: the same computation in PyTorch, plus Jacobians
import torch
torch.set_default_dtype(torch.float64)

x = torch.tensor([2.0, 1.0], requires_grad=True)
f = (x[0]*x[1] + torch.sin(x[0]))*torch.exp(-x[1])
f.backward()
print(f"f = {f.item():.6f},  grad = {x.grad.numpy().round(6)}")
print("grad_fn chain:", f.grad_fn.name(), "<-",
      f.grad_fn.next_functions[0][0].name())

# Jacobian of a map R^3 -> R^2: reverse mode builds it row by row
F = lambda x: torch.stack([x[0]*x[1]*x[2], x[0]**2 + torch.sin(x[2])])
J = torch.autograd.functional.jacobian(F, torch.tensor([1.0, 2.0, 0.0]))
print("Jacobian =\n", J.numpy().round(6))
