# Program 2.10: a minimal reverse-mode automatic differentiation engine
import math

class Var:
    def __init__(self, value, parents=()):
        self.value, self.parents, self.adj = value, parents, 0.0
    def __add__(self, o): return Var(self.value + o.value, ((self, 1.0), (o, 1.0)))
    def __mul__(self, o):
        return Var(self.value*o.value, ((self, o.value), (o, self.value)))
    def backward(self):
        order, seen = [], set()
        def visit(v):                             # topological ordering
            if id(v) not in seen:
                seen.add(id(v))
                for p, _ in v.parents: visit(p)
                order.append(v)
        visit(self); self.adj = 1.0               # seed: df/df = 1
        for v in reversed(order):                 # sweep outputs -> inputs
            for p, local in v.parents:
                p.adj += local*v.adj              # chain rule accumulation

def sin(x): return Var(math.sin(x.value), ((x, math.cos(x.value)),))
def exp(x): return Var(math.exp(x.value), ((x, math.exp(x.value)),))
def neg(x): return Var(-x.value, ((x, -1.0),))

x1, x2 = Var(2.0), Var(1.0)
f = (x1*x2 + sin(x1))*exp(neg(x2))
f.backward()
print(f"f = {f.value:.6f},  df/dx1 = {x1.adj:.6f},  df/dx2 = {x2.adj:.6f}")
