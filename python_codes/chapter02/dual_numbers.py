# Program 2.9: forward-mode automatic differentiation with dual numbers
import math

class Dual:
    """a + b*eps with eps^2 = 0; b carries the derivative (tangent)."""
    def __init__(self, a, b=0.0): self.a, self.b = a, b
    def _lift(self, o): return o if isinstance(o, Dual) else Dual(o)
    def __add__(self, o): o = self._lift(o); return Dual(self.a + o.a, self.b + o.b)
    __radd__ = __add__
    def __sub__(self, o): o = self._lift(o); return Dual(self.a - o.a, self.b - o.b)
    def __mul__(self, o):
        o = self._lift(o); return Dual(self.a*o.a, self.a*o.b + self.b*o.a)
    __rmul__ = __mul__
    def __neg__(self): return Dual(-self.a, -self.b)

def sin(d): return Dual(math.sin(d.a), math.cos(d.a)*d.b)
def exp(d): return Dual(math.exp(d.a), math.exp(d.a)*d.b)

f = lambda x1, x2: (x1*x2 + sin(x1))*exp(-x2)
# seed the tangent of x1 (then x2) with 1 to get each partial derivative
d1 = f(Dual(2.0, 1.0), Dual(1.0, 0.0))
d2 = f(Dual(2.0, 0.0), Dual(1.0, 1.0))
print(f"f(2,1)     = {d1.a:.6f}")
print(f"df/dx1     = {d1.b:.6f}")
print(f"df/dx2     = {d2.b:.6f}")
g = lambda x: x*x*x + 2*x                         # p(x) = x^3 + 2x
print("p(2), p'(2) =", g(Dual(2.0, 1.0)).a, g(Dual(2.0, 1.0)).b)
