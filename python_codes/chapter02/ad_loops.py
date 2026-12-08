# Program 2.12: automatic differentiation through a loop (Newton's method for
# sqrt(a)), with dual numbers and with PyTorch autograd
import math, torch

class Dual:
    def __init__(self, a, b=0.0): self.a, self.b = a, b
    def __add__(self, o): return Dual(self.a + o.a, self.b + o.b)
    def __mul__(self, o): return Dual(self.a*o.a, self.a*o.b + self.b*o.a)
    def __truediv__(self, o):                     # quotient rule
        return Dual(self.a/o.a, (self.b*o.a - self.a*o.b)/o.a**2)

def newton_sqrt(a, x, iters=5):
    half = a.__class__(0.5) if isinstance(a, Dual) else 0.5
    for k in range(iters):                        # x <- (x + a/x)/2
        x = (x + a/x)*half
        if isinstance(a, Dual):
            print(f"  k={k+1}: x = {x.a:.10f}   dx/da = {x.b:.10f}")
    return x

if __name__ == "__main__":
    print("dual numbers, a = 2, x0 = 1 (seed da = 1):")
    newton_sqrt(Dual(2.0, 1.0), Dual(1.0, 0.0))
    print(f"exact: sqrt(2) = {math.sqrt(2):.10f}   1/(2 sqrt 2) = {0.5/math.sqrt(2):.10f}")
    a = torch.tensor(2.0, dtype=torch.float64, requires_grad=True)
    x = newton_sqrt(a, torch.tensor(1.0, dtype=torch.float64))
    x.backward()
    print(f"PyTorch autograd through the loop: dx/da = {a.grad.item():.10f}")
