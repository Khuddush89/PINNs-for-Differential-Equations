"""Print the Python and library versions; record them when comparing results."""
import platform, importlib
print("Python", platform.python_version(), "on", platform.platform())
for name in ("numpy", "scipy", "sympy", "matplotlib", "mpmath", "torch"):
    try:
        print(f"{name:11s}", importlib.import_module(name).__version__)
    except ImportError:
        print(f"{name:11s} not installed")
