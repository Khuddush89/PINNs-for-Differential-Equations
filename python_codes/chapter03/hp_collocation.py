# Program 3.15: number of collocation points -- training loss versus the
# residual and the error away from the collocation points
from poisson1d import train_poisson, errors, test_residual

if __name__ == "__main__":
    print("   N    training loss   rms test residual   rel. L2 error")
    for n in (4, 8, 16, 64):
        u, h = train_poisson(n_col=n)
        print(f"  {n:3d}     {h[-1]:.3e}        {test_residual(u):.3e}        "
              f"{errors(u)[0]:.3e}")
