#!/usr/bin/env python3
"""Compare Chapter 5 errors on shared grids using archived PINN results.

Run from any directory. In the book this file lives in projects/; in the
public companion it lives in scripts/. It requires only NumPy and reads
numerical_results/chapter05 relative to that distribution's root.

No network is trained and no archived file is modified. The classical
advection and wave values come from closed-form amplification formulas
for the schemes and parameters in fd_pde.py. Marching and NLS figures
available only in stdout retain the precision of those archived records.
"""
from pathlib import Path
import math
import re

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "numerical_results" / "chapter05"
INPUT_NAMES = (
    "advection_data.npz",
    "wave_data.npz",
    "wave_march.txt",
    "schrodinger.txt",
)


def archived_array(filename, key):
    with np.load(DATA / filename, allow_pickle=False) as archive:
        value = np.array(archive[key], dtype=float, copy=True)
    if value.shape != (101, 101) or not np.isfinite(value).all():
        raise ValueError(f"Unexpected data in {filename}:{key}: {value.shape}")
    return value


def relative_l2(value, exact):
    return float(np.linalg.norm(value - exact) / np.linalg.norm(exact))


def advection_comparison():
    """Use 100 distinct points shared by the PINN and 200-point FD grid."""
    beta, nx = 30.0, 200
    nt = int(math.ceil(beta * nx / (2 * math.pi) / 0.8))
    courant = beta * nx / (2 * math.pi * nt)
    theta = 2 * math.pi / nx
    x = 2 * math.pi * np.arange(100) / 100
    exact = np.sin(x - beta)
    amplification = {
        "upwind": 1 - courant * (1 - np.exp(-1j * theta)),
        "Lax-Wendroff": 1 - 1j * courant * np.sin(theta)
        + courant**2 * (np.cos(theta) - 1),
    }
    errors = {}
    for name, key in (("PINN soft", "U_soft"), ("PINN hard", "U_hard"),
                      ("PINN marching", "U_march")):
        # The final archived spatial point duplicates x=0 periodically.
        errors[name] = relative_l2(archived_array("advection_data.npz", key)[:-1, -1], exact)
    for name, factor in amplification.items():
        value = np.imag(np.exp(1j * x) * factor**nt)
        errors[name] = relative_l2(value, exact)
    return {"beta": beta, "T": 1.0, "nx": nx, "nt": nt,
            "courant": courant, "shared_spatial_nodes": 100,
            "relative_l2_terminal": errors}


def leapfrog_error(T, nx, spatial_indices, time_indices):
    """Nodal sine-mode solution with the implemented zero-velocity start.

    The Taylor start gives cos(omega_m) for each mode. Thus the recurrence
    is exactly cos(n*omega_m), where omega_m=2*asin(r*sin(m*pi/(2*nx))).
    """
    nt = int(2 * nx * T)
    r = T * nx / nt
    x = np.asarray(spatial_indices, dtype=float) / nx
    n = np.asarray(time_indices, dtype=float)
    t = n * T / nt
    value = np.zeros((len(x), len(n)))
    exact = np.zeros_like(value)
    for mode, amplitude in ((1, 1.0), (3, 0.5)):
        spatial = amplitude * np.sin(mode * np.pi * x[:, None])
        omega = 2 * np.arcsin(r * np.sin(mode * np.pi / (2 * nx)))
        value += spatial * np.cos(omega * n[None, :])
        exact += spatial * np.cos(mode * np.pi * t[None, :])
    return value - exact


def wave_comparison():
    results = []
    for T, nx, x_stride, t_stride, pinn_stride in (
        (1, 50, 1, 1, 2),
        (4, 200, 2, 16, 1),
    ):
        nt = 2 * nx * T
        error = archived_array("wave_data.npz", f"E{T}")[::pinn_stride, :]
        classical = leapfrog_error(
            T, nx, np.arange(0, nx + 1, x_stride), np.arange(0, nt + 1, t_stride)
        )
        if error.shape != classical.shape:
            raise ValueError("PINN and leapfrog grids do not have the same shape")
        results.append({
            "T": T, "nx": nx, "nt": nt, "courant": 0.5,
            "shared_grid_shape": list(error.shape),
            "pinn_spacetime_max": float(np.abs(error).max()),
            "leapfrog_spacetime_max": float(np.abs(classical).max()),
            "pinn_terminal_max": float(np.abs(error[:, -1]).max()),
            "leapfrog_terminal_max": float(np.abs(classical[:, -1]).max()),
        })
    # The source uses x=j/100 and 26 times per unit-length window.
    # Its four windows therefore cover precisely the T=4 shared grid above.
    number = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?"
    rows = re.findall(rf"^\s*([1-4])\s+({number})\s+({number})\s+({number})\s*$",
                      (DATA / "wave_march.txt").read_text(), re.M)
    if [int(row[0]) for row in rows] != [1, 2, 3, 4]:
        raise ValueError("Expected the four archived wave-marching windows")
    results[1]["marching_window_maxima_from_stdout"] = [float(row[2]) for row in rows]
    results[1]["marching_spacetime_max_from_stdout"] = max(float(row[2]) for row in rows)
    return results


def nls_terminal_scope():
    """Read the explicitly printed terminal errors, without inferring argmax."""
    text = (DATA / "schrodinger.txt").read_text()
    number = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?"
    match = re.search(rf"max \|h - h_exact\|\s+({number}), at t = 2:\s+({number})", text)
    if match is None:
        raise ValueError("The archived NLS terminal PINN error is missing")
    rows = re.findall(rf"^\s*(256|512)\s+({number})\s+({number})\s*$", text, re.M)
    split_step = next((float(err) for n, dt, err in rows if int(n) == 256 and float(dt) == 0.01), None)
    if split_step is None:
        raise ValueError("The archived NLS split-step reference is missing")
    terminal = float(match[2])
    return {"T": 2.0, "pinn_global_max_printed": float(match[1]),
            "pinn_terminal_max_printed": terminal,
            "split_step_terminal_max_printed": split_step,
            "printed_terminal_error_ratio": terminal / split_step,
            "scope": "Complex absolute spatial maximum at T=2, on each method's own grid in [-5,7].",
            "limit": "Printed equality of global and terminal PINN errors does not locate the unrounded global maximum."}


def collect_comparisons():
    return {"advection": advection_comparison(), "wave": wave_comparison(),
            "nls": nls_terminal_scope()}


def render(results):
    lines = ["Chapter 5 comparisons from archived data; no PINN training.",
             "Classical values use the schemes' closed-form nodal amplification.", "",
             "Advection: beta=30, t=1; relative spatial L2 error on 100 shared periodic nodes.",
             "Classical grid: nx=200, nt=1194, Courant=0.7997735834."]
    for name, value in results["advection"]["relative_l2_terminal"].items():
        lines.append(f"  {name:18s} {value:.3e}")
    lines += ["", "Wave: maximum absolute error on the same space-time grid for both methods."]
    for row in results["wave"]:
        nspace, ntime = row["shared_grid_shape"]
        lines.append(f"  T={row['T']}, shared grid {nspace} x {ntime}; leapfrog nx={row['nx']}, nt={row['nt']}, r=0.5")
        lines.append(f"    PINN space-time maximum       {row['pinn_spacetime_max']:.3e}")
        lines.append(f"    leapfrog space-time maximum   {row['leapfrog_spacetime_max']:.3e}")
        lines.append(f"    PINN terminal spatial maximum {row['pinn_terminal_max']:.3e}")
        lines.append(f"    leapfrog terminal maximum     {row['leapfrog_terminal_max']:.3e}")
        if "marching_spacetime_max_from_stdout" in row:
            lines.append(f"    marching space-time maximum   {row['marching_spacetime_max_from_stdout']:.3e} (archived stdout)")
    lines += ["  Marching uses the same 101 spatial nodes and 101 times on [0,4].",
              "  Only its rounded window maxima were saved; no pointwise marching array is available.", ""]
    nls = results["nls"]
    lines += ["NLS: printed terminal complex spatial maximum errors at t=2.",
              f"  PINN                            {nls['pinn_terminal_max_printed']:.3e}",
              f"  split-step, n=256, dt=0.01       {nls['split_step_terminal_max_printed']:.3e}",
              f"  terminal error ratio            {nls['printed_terminal_error_ratio']:.3f}",
              "  These maxima use each method's own spatial grid within [-5,7].",
              "  Equal rounded global/terminal PINN maxima do not locate the unrounded peak."]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    print(render(collect_comparisons()), end="")
