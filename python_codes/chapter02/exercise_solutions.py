# Numerical answers for the Chapter 2 exercises (solutions manual)
import math
import numpy as np
import torch
torch.set_default_dtype(torch.float64); torch.set_num_threads(1)
sig = lambda z: 1/(1 + np.exp(-z))

print("A1  perceptron for OR, w=0, b=0, eta=1, output 1 if z>0")
X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]]); T = np.array([0, 1, 1, 1])
w, b = np.zeros(2), 0.0
for ep in range(1, 20):
    mis = 0
    for x, t in zip(X, T):
        y = 1 if w @ x + b > 0 else 0
        if y != t:
            w, b, mis = w + (t - y)*x, b + (t - y), mis + 1
    print(f"    epoch {ep}: w = {w}, b = {b:g}, mistakes = {mis}")
    if mis == 0: break
print("A2  parameters of 3-50-50-50-2:", 3*50 + 50 + 2*(50*50 + 50) + 50*2 + 2)
print(f"A5  z = {1*0.2 - 2*0.1 + 0.5*1 + 0.3:.6f}, sigma(z) = {sig(0.8):.6f}")
hat = lambda x: max(x + 1, 0) - 2*max(x, 0) + max(x - 1, 0)
print("A6  hat at -0.5, 0, 0.3, 2:", [round(hat(x), 6) for x in (-0.5, 0, 0.3, 2)])
print(f"A7  u(0) = {np.tanh(0) + 3*np.tanh(0.5) + 0.2:.6f}")
print(f"A8  f(1) = {math.sin(1):.6f}, f'(1) = {2*math.sin(1) + math.cos(1):.6f}")
x = 1.0
for k in range(3): x -= 0.1*4*x
print(f"A9  x_3 = {x:.6f}")
print(f"A11 Glorot bound (50,50) = {math.sqrt(6/100):.6f}, He std (100) = {math.sqrt(2/100):.6f}")

print("B1  1-1-1 network, x=2, t=1")
x, t, w1, b1, w2, b2 = 2.0, 1.0, 0.5, 0.0, 1.5, 0.1
def loss(w1, b1, w2, b2):
    return 0.5*(w2*math.tanh(w1*x + b1) + b2 - t)**2
a1 = math.tanh(w1*x + b1); yh = w2*a1 + b2; d2 = yh - t; d1 = d2*w2*(1 - a1**2)
print(f"    a1 = {a1:.6f}, yhat = {yh:.6f}, L = {loss(w1, b1, w2, b2):.6f}")
print(f"    delta2 = {d2:.6f}, dL/dw2 = {d2*a1:.6f}, delta1 = {d1:.6f}, "
      f"dL/dw1 = {d1*x:.6f}")
h = 1e-4
fd = (loss(w1 + h, b1, w2, b2) - loss(w1 - h, b1, w2, b2))/(2*h)
print(f"B2  central difference dL/dw1 = {fd:.8f}, error = {abs(fd - d1*x):.1e}")
xv = torch.tensor(0.5, requires_grad=True)
W = torch.tensor([2.0, -1.0]); B = torch.tensor([0.0, 0.5]); V = torch.tensor([1.0, 3.0])
u = (V*torch.tanh(W*xv + B)).sum() + 0.2
d = [u]
for k in range(3):
    d.append(torch.autograd.grad(d[-1], xv, create_graph=True)[0])
th = np.tanh(np.array([1.0, 0.0])); s2 = 1 - th**2
hand = np.sum(np.array([1.0, 3.0])*np.array([2.0, -1.0])**3*(-2*s2*(1 - 3*th**2)))
print(f"B3  u_xxx(0.5): autograd = {d[3].item():.6f}, formula = {hand:.6f}")
print(f"B4  grad = ({4 + 2*math.exp(2):.6f}, {1 + math.exp(2):.6f})")
x1 = torch.tensor(1.0, requires_grad=True); x2 = torch.tensor(math.pi/2, requires_grad=True)
f = torch.sin(x1*x2) + x2**2; f.backward()
print(f"B5  f = {f.item():.6f}, grad = ({x1.grad.item():.6f}, {x2.grad.item():.6f})")
M = np.array([[1 - 0.5, -0.5*0.25], [1.0, 0.25]])
print(f"B6  eigenvalue moduli = {np.abs(np.linalg.eigvals(M)).round(6)}")
print(f"B7  eta* = {2/26:.6f}, rate = {24/26:.6f}")
w = 0.0
for xi, yi in [(3, 6.2), (2, 3.9), (1, 2.0)]:
    w -= 0.05*(w*xi - yi)*xi; print(f"B8  after (x={xi}): w = {w:.6f}")
print(f"B10 k >= 10 ln 99 = {10*math.log(99):.3f}")
xs = np.linspace(0, 1, 100001)
net = 0.25*np.maximum(xs, 0) + 1.5*np.maximum(xs - 0.5, 0)
print(f"B11 max |net - x^3| = {np.max(np.abs(net - xs**3)):.6f} at x = {xs[np.argmax(np.abs(net - xs**3))]:.4f}")
Hm = torch.autograd.functional.hessian(lambda p: p[0]**2*p[1] + p[1]**3,
                                       torch.tensor([1.0, 2.0]))
print("B12 Hessian =", Hm.numpy().tolist())

xs = np.linspace(0, 1, 100001); t = np.linspace(0, 1, 5)
print(f"C1  max |I_4 x^2 - x^2| = {np.max(np.abs(np.interp(xs, t, t**2) - xs**2)):.6f}, "
      f"bound h^2/8 max|f''| = {0.25**2/8*2:.6f}")
grad = lambda p: np.array([p[0], 25*p[1]]); fq = lambda p: 0.5*(p[0]**2 + 25*p[1]**2)
for name, nest in [("heavy ball", False), ("Nesterov", True)]:
    p, v = np.array([1.0, 1.0]), np.zeros(2)  # PyTorch conventions
    for k in range(1, 51):
        g = grad(p); v = 0.5*v + g
        p = p - 0.04*((g + 0.5*v) if nest else v)
    print(f"C5  {name:10s} eta=0.04 beta=0.5: f after 50 steps = {fq(p):.3e}")
torch.manual_seed(0)
p = torch.tensor([-1.5, 2.0], requires_grad=True)
opt = torch.optim.Adam([p], lr=0.01)
rosen = lambda p: (1 - p[0])**2 + 100*(p[1] - p[0]**2)**2
for k in range(1, 5001):
    L = rosen(p); opt.zero_grad(); L.backward(); opt.step()
    if k in (1000, 5000):
        print(f"C6  Adam on Rosenbrock, k={k}: x = ({p[0].item():.4f}, "
              f"{p[1].item():.4f}), f = {rosen(p).item():.3e}")
print(f"C7  eta = {4/36:.6f}, beta = {(4/6)**2:.6f}, rate = {4/6:.6f}")
torch.manual_seed(0)
xx = torch.linspace(-1, 1, 41).reshape(-1, 1); yy = torch.sin(math.pi*xx)
for depth in (1, 2):
    torch.manual_seed(0)
    layers, n = [], 1
    for _ in range(depth): layers += [torch.nn.Linear(n, 20), torch.nn.Tanh()]; n = 20
    model = torch.nn.Sequential(*layers, torch.nn.Linear(20, 1))
    opt = torch.optim.Adam(model.parameters(), lr=0.01)
    for k in range(2000):
        L = torch.mean((model(xx) - yy)**2); opt.zero_grad(); L.backward(); opt.step()
    with torch.no_grad():
        final_mse = torch.mean((model(xx) - yy)**2).item()
    print(f"C8  {depth} hidden layer(s) of width 20, 2000 Adam steps: MSE = {final_mse:.3e}")
print(f"C10 smallest L with 4^-L < 1e-6: {math.ceil(6/math.log10(4))}")
