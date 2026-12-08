# Program 3.14: effect of the Adam learning rate on the Poisson PINN
from poisson1d import train_poisson, errors

if __name__ == "__main__":
    print("learning rate   loss at 300    loss at 3000   rel. L2 error")
    for lr in (1e-4, 1e-3, 1e-2, 5e-2):
        u, h = train_poisson(lr=lr)
        print(f"   {lr:7.0e}      {h[299]:.3e}      {h[-1]:.3e}      {errors(u)[0]:.3e}")
