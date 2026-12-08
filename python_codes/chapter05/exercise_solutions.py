# Program 5.16: numerical answers to the exercises of Chapter 5 (used in
# the solutions manual; every printed number is quoted there).
import math
import numpy as np
pi = math.pi
print("A2  five-point Laplacian of sin(pi x) sin(pi y) at (1/2,1/2), h = 1/4:")
h = 0.25; s = math.sin(pi/4); val = 4*(1 - s)/h**2
print(f"    -Delta_h u = {val:.6f}, exact {2*pi**2:.6f}, ratio {val/(2*pi**2):.6f}, "
      f"formula {4*math.sin(pi*h/2)**2/(pi*h)**2:.6f}")
print(f"A4  FTCS limit k <= h^2/(2 kappa) = {0.05**2/(2*0.1):.6f}")
hh = 2*pi/200; print(f"A5  CFL: k <= h/beta = {hh/30:.7f}, at least {math.ceil(30/hh)} steps")
u = math.exp(-pi**2*0.1) - 0.5*math.exp(-9*pi**2*0.1)
print(f"A6  u(1/2, 0.1) = {u:.6f}  (terms {math.exp(-pi**2*0.1):.6f}, {0.5*math.exp(-9*pi**2*0.1):.2e})")
print(f"A7  d'Alembert u(1,1) = {(1 + math.exp(-4))/2:.6f}")
for Re in (40.0, 100.0):
    print(f"A9  Re = {Re:.0f}: lambda = {Re/2 - math.sqrt(Re**2/4 + 4*pi**2):.6f}, sqrt = {math.sqrt(Re**2/4 + 4*pi**2):.6f}")
nu = 0.01/pi; print(f"A10 phi_0(1) = exp(1/(pi nu)) = exp({1/(pi*nu):.1f}) = {math.exp(1/(pi*nu)):.3e}")
print(f"A12 n = 10: d = 6 -> {10**6} unknowns, {8*10**6/1e6:.0f} MB; d = 10 -> {10**10:.0e} unknowns, {8*10**10/1e9:.0f} GB")
print(f"B1  CN: 50 steps x 8 x 49 = {50*8*49} operations (tridiagonal elimination)")
print(f"B3  energy norm of sin(pi x) cos(pi t): sqrt(pi^2/2) = {math.sqrt(pi**2/2):.6f}")
print(f"B4  upwind numerical diffusion D = beta h (1 - c)/2 = {1*0.01*0.5/2:.6f}")
g2 = 1 - 0.64*0.36*(1 - math.cos(pi/2))**2
print(f"B5  Lax-Wendroff |g|^2 = {g2:.6f}, |g| = {math.sqrt(g2):.6f}; upwind |g| = "
      f"{abs(1 - 0.8 + 0.8*np.exp(-1j*pi/2)):.6f}")
print(f"B6  disk bound R^2/(2d) max|r| = {1/4*1e-3:.2e}")
print(f"B7  slit: alpha = 1/2, ratio 2^(1/2) = {2**0.5:.6f}; L-shape 2^(2/3) = {2**(2/3):.6f}")
u1, u2 = math.exp(-0.2*pi**2*0.5), math.exp(-0.2*pi**2)
print(f"B10 u(1/2,0.5) = {u1:.6f}, u(1/2,1) = {u2:.6f}, kappa = {math.log(u1/u2)/(pi**2*0.5):.6f}")
print(f"B11 shock width 4 nu artanh(0.9) = {4*nu*math.atanh(0.9):.6f} (artanh 0.9 = {math.atanh(0.9):.6f})")
print(f"B12 central FD needs h < 2 nu = {2*nu:.7f}: n > {2/(2*nu):.2f}, n = {math.floor(2/(2*nu)) + 1}")
th = 2*np.pi*np.arange(64)/64; xc, yc = 0.5 + 0.5*np.cos(th), 0.5 + 0.5*np.sin(th)
print(f"A14 mean of sinh(pi y) sin(pi x)/sinh(pi) on the circle (64-point rule) = "
      f"{np.mean(np.sinh(pi*yc)/np.sinh(pi)*np.sin(pi*xc)):.6f}, centre value {math.sinh(pi/2)/math.sinh(pi):.6f}")
