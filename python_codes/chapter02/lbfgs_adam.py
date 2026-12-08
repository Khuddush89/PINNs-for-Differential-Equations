# Program 2.15: Adam versus Adam followed by L-BFGS for fitting sin(pi x)
# with a 1-20-1 tanh network (the strategy used for PINNs later on)
import math, torch
torch.set_default_dtype(torch.float64); torch.set_num_threads(1)

def make_model(seed=0):
    torch.manual_seed(seed)
    return torch.nn.Sequential(torch.nn.Linear(1, 20), torch.nn.Tanh(),
                               torch.nn.Linear(20, 1))

x = torch.linspace(-1, 1, 41).reshape(-1, 1); y = torch.sin(math.pi*x)
loss_fn = lambda m: torch.mean((m(x) - y)**2)

def run(n_adam, n_lbfgs, seed=0):
    model, hist = make_model(seed), []
    opt = torch.optim.Adam(model.parameters(), lr=0.01)
    for k in range(n_adam):
        L = loss_fn(model); opt.zero_grad(); L.backward(); opt.step()
        hist.append(L.item())
    opt = torch.optim.LBFGS(model.parameters(), lr=1.0, max_iter=1,
                            history_size=50, line_search_fn="strong_wolfe",
                            tolerance_grad=1e-14, tolerance_change=1e-16)
    def closure():
        opt.zero_grad(); L = loss_fn(model); L.backward(); return L
    for k in range(n_lbfgs):
        hist.append(opt.step(closure).item())
    return model, hist

if __name__ == "__main__":
    _, h1 = run(3000, 0)
    _, h2 = run(1000, 2000)
    print("iteration   Adam only     Adam (1000) + L-BFGS")
    for k in (1000, 1500, 2000, 3000):
        print(f"{k:6d}      {h1[k - 1]:.3e}     {h2[k - 1]:.3e}")
