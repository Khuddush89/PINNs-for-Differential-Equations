# Program 2.4: Yarotsky's deep ReLU approximation of x^2 on [0, 1]
# f_m(x) = x - sum_{s=1}^m g_s(x)/4^s, g_s = g o ... o g (s times)
import numpy as np

relu = lambda z: np.maximum(z, 0.0)
g = lambda x: 2*relu(x) - 4*relu(x - 0.5) + 2*relu(x - 1)   # hat function

def f_deep(x, m):
    out, gs = x.copy(), x.copy()
    for s in range(1, m + 1):                     # one hidden layer per s
        gs = g(gs)
        out = out - gs/4**s
    return out

if __name__ == "__main__":
    x = np.linspace(0, 1, 2**14 + 1)
    print(" m   max error    2^(-2m-2)    deep: layers x width   shallow: neurons")
    for m in range(1, 7):
        err = np.max(np.abs(f_deep(x, m) - x**2))
        print(f"{m:2d}   {err:.4e}   {2.0**(-2*m - 2):.4e}        {m:2d} x 5"
              f"                 {2**m:3d}")
