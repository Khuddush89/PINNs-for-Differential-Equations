# Program 3.7: collocation point sets in [0,1]^2 -- uniform grid, uniform
# random, Latin hypercube and scrambled Sobol -- and the error of the
# Monte Carlo estimate of a residual-type integral
import numpy as np
from scipy.stats import qmc

def point_set(kind, n, seed):
    rng = np.random.default_rng(seed)
    if kind == "grid":                            # midpoints of an m x m grid
        m = int(round(np.sqrt(n))); g = (np.arange(m) + 0.5)/m
        return np.array([[x, y] for x in g for y in g])
    if kind == "random":
        return rng.random((n, 2))
    if kind == "LHS":
        return qmc.LatinHypercube(d=2, seed=rng).random(n)
    if kind == "Sobol":
        return qmc.Sobol(d=2, scramble=True, seed=rng).random(n)

def fill_distance(P, m=201):
    g = np.linspace(0, 1, m); G = np.array(np.meshgrid(g, g)).reshape(2, -1).T
    d = np.sqrt(((G[:, None, :] - P[None, :, :])**2).sum(-1)).min(1)
    return d.max()

# model squared residual r(x,y)^2 = exp(x) y^2, exact integral (e - 1)/3
g2 = lambda P: np.exp(P[:, 0])*P[:, 1]**2
I = (np.e - 1)/3

if __name__ == "__main__":
    kinds = ["grid", "random", "LHS", "Sobol"]
    print("N = 16 points:   discrepancy   min distance   fill distance")
    for kind in kinds:
        P = point_set(kind, 16, 0)
        dmin = min(np.linalg.norm(P[i] - P[j]) for i in range(16) for j in range(i))
        print(f"  {kind:7s}        {qmc.discrepancy(P):.4f}        {dmin:.4f}"
              f"         {fill_distance(P):.4f}")
    print(f"rms error of the mean of r^2 (exact {I:.6f}), 50 seeds:")
    print("     N      grid        random       LHS          Sobol")
    for n in (16, 64, 256, 1024):
        row = []
        for kind in kinds:
            errs = [np.mean(g2(point_set(kind, n, s))) - I for s in range(50)]
            row.append(np.sqrt(np.mean(np.square(errs))))
        print(f"  {n:5d}  " + "  ".join(f"{e:.3e}" for e in row))
