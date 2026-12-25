# Program 2.19: training and validation error for noisy data: overfitting,
# and the effect of an L2 penalty on the weights (regularisation)
import math, torch
torch.set_default_dtype(torch.float64); torch.set_num_threads(1)

torch.manual_seed(1)
xtr = torch.linspace(-1, 1, 15).reshape(-1, 1)
ytr = torch.sin(math.pi*xtr) + 0.2*torch.randn_like(xtr)    # noisy data
xva = torch.linspace(-1, 1, 201).reshape(-1, 1)
yva = torch.sin(math.pi*xva)                                # clean truth

def train(lam, iters=20000, log_every=100):
    torch.manual_seed(0)
    model = torch.nn.Sequential(torch.nn.Linear(1, 50), torch.nn.Tanh(),
                                torch.nn.Linear(50, 50), torch.nn.Tanh(),
                                torch.nn.Linear(50, 1))
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    hist = []
    for k in range(1, iters + 1):
        L = torch.mean((model(xtr) - ytr)**2)
        penalty = sum((p**2).sum() for name, p in model.named_parameters()
                      if "weight" in name)
        opt.zero_grad(); (L + lam*penalty).backward(); opt.step()
        if k % log_every == 0:
            with torch.no_grad():
                tr = torch.mean((model(xtr) - ytr)**2).item()
                hist.append((k, tr, torch.mean((model(xva) - yva)**2).item()))
    return model, hist

if __name__ == "__main__":
    noise = torch.mean((ytr - torch.sin(math.pi*xtr))**2).item()
    print(f"mean squared noise in the training data = {noise:.4f}")
    for lam in (0.0, 1e-3):
        _, hist = train(lam)
        print(f"penalty lambda = {lam:g}:")
        for k, tr, va in hist:
            if k in (1000, 5000, 20000):
                print(f"  iteration {k:5d}: training MSE {tr:.4f}, "
                      f"validation MSE {va:.4f}")
        best = min(hist, key=lambda r: r[2])
        print(f"  smallest validation MSE {best[2]:.4f} at iteration {best[0]}")
