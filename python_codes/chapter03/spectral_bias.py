# Program 3.16: spectral bias -- the same PINN and training budget for
# solutions sin(k pi x) of increasing frequency k (128 collocation points)
from poisson1d import train_poisson, errors, Sine

if __name__ == "__main__":
    print("   k    final loss    rel. L2 error")
    for k in (1, 2, 4, 8):
        u, h = train_poisson(k=k, n_col=128)
        print(f"   {k}    {h[-1]:.3e}     {errors(u, k)[0]:.3e}")
    print("remedy: sine activation and learning rate 1e-2")
    for k in (4, 8):
        u, h = train_poisson(k=k, n_col=128, act=Sine, lr=1e-2)
        print(f"   {k}    {h[-1]:.3e}     {errors(u, k)[0]:.3e}")
