# Program 3.13: effect of the activation function and of the network size
# on the Poisson PINN (hard constraints, Adam lr = 1e-3, 3000 iterations);
# first, the spread over five random initialisations of the default run
import torch
from poisson1d import train_poisson, errors, Sine

if __name__ == "__main__":
    errs = [errors(train_poisson(seed=s)[0])[0] for s in range(5)]
    print("default run (tanh, 1-20-20-1), rel. L2 error for seeds 0-4:")
    print("  " + "  ".join(f"{e:.2e}" for e in errs))
    print("activation   final loss   rel. L2 error")
    for name, act in [("tanh", torch.nn.Tanh), ("sin", Sine),
                      ("SiLU", torch.nn.SiLU), ("ReLU", torch.nn.ReLU)]:
        u, h = train_poisson(act=act)
        print(f"  {name:8s}   {h[-1]:.3e}    {errors(u)[0]:.3e}")
    print("rel. L2 error (tanh) for width x depth (hidden layers):")
    print("  width    depth 1     depth 2     depth 3")
    for width in (5, 10, 20, 40):
        row = [errors(train_poisson(width=width, depth=d)[0])[0] for d in (1, 2, 3)]
        print(f"  {width:4d}    " + "   ".join(f"{e:.3e}" for e in row))
