"""Exercise 6.22: a PINN for a mixed delay-advance equation.

Run from any directory with Python 3 and PyTorch installed:
    python projects/ex6_22.py

The prescribed data are exp(t) on [-1, 0] and [2, 3]. Only these exterior
values and the differential residual enter training. The exact solution
exp(t) on (0, 2) is used only for the final independent test.

All runs use one CPU thread and float64. Standard output includes the
settings, environment and one machine-readable RESULT record per seed.
The final objective is recomputed at the returned parameters. L-BFGS
closure evaluations are reported separately from optimiser iterations.
"""

import argparse
import json
import math
import os
import platform
import time

# Set thread limits before importing the numerical runtime.
for _name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
              "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_name] = "1"

import torch
from torch import nn


SETTINGS = {
    "device": "cpu",
    "dtype": "float64",
    "cpu_threads": 1,
    "interval": [0.0, 2.0],
    "network_layers": [1, 32, 32, 1],
    "activation": "tanh",
    "input": "t - 1",
    "initialisation": "Xavier normal weights, gain 1; zero biases",
    "trial": "1 + (exp(2)-1)*t/2 + t*(2-t)*N(t-1)",
    "collocation_points": 128,
    "collocation_rule": "uniform midpoints of [0,2]",
    "loss": "mean squared mixed-equation residual",
    "adam_steps": 2000,
    "adam_learning_rate": 0.001,
    "lbfgs_max_iter": 600,
    "lbfgs_max_eval": 900,
    "lbfgs_history_size": 100,
    "lbfgs_learning_rate": 1.0,
    "lbfgs_tolerance_grad": 1e-10,
    "lbfgs_tolerance_change": 1e-14,
    "lbfgs_line_search": "strong_wolfe",
    "test_points": 2001,
    "test_rule": "uniform grid of [0,2], including endpoints",
    "relative_l2": "composite-trapezoid error norm / exact norm",
    "rms_residual": "unweighted RMS over all test points",
    "interior_supervised_data": False,
}


def make_network(seed):
    torch.manual_seed(seed)
    net = nn.Sequential(
        nn.Linear(1, 32), nn.Tanh(),
        nn.Linear(32, 32), nn.Tanh(),
        nn.Linear(32, 1),
    )
    for layer in net:
        if isinstance(layer, nn.Linear):
            nn.init.xavier_normal_(layer.weight, gain=1.0)
            nn.init.zeros_(layer.bias)
    return net


def fit(seed):
    net = make_network(seed)
    nodes = (2.0 / SETTINGS["collocation_points"]) * (
        torch.arange(SETTINGS["collocation_points"])[:, None] + 0.5
    )

    def trial(t):
        return (1.0 + (math.exp(2.0) - 1.0) * t / 2.0
                + t * (2.0 - t) * net(t - 1.0))

    def extended(t):
        # The exp(t) branch is selected only for the prescribed exterior data.
        interior = (t >= 0.0) & (t <= 2.0)
        return torch.where(interior, trial(t), torch.exp(t))

    def residual(points, create_graph):
        t = points.detach().clone().requires_grad_(True)
        y = trial(t)
        derivative = torch.autograd.grad(
            y, t, grad_outputs=torch.ones_like(y),
            create_graph=create_graph,
        )[0]
        return (derivative - (math.e / 2.0) * extended(t - 1.0)
                - (1.0 / (2.0 * math.e)) * extended(t + 1.0))

    def objective():
        return residual(nodes, create_graph=True).square().mean()

    started = time.perf_counter()
    adam = torch.optim.Adam(net.parameters(), lr=SETTINGS["adam_learning_rate"])
    for _ in range(SETTINGS["adam_steps"]):
        adam.zero_grad(set_to_none=True)
        loss = objective()
        loss.backward()
        adam.step()

    parameters = list(net.parameters())
    lbfgs = torch.optim.LBFGS(
        parameters,
        lr=SETTINGS["lbfgs_learning_rate"],
        max_iter=SETTINGS["lbfgs_max_iter"],
        max_eval=SETTINGS["lbfgs_max_eval"],
        history_size=SETTINGS["lbfgs_history_size"],
        tolerance_grad=SETTINGS["lbfgs_tolerance_grad"],
        tolerance_change=SETTINGS["lbfgs_tolerance_change"],
        line_search_fn=SETTINGS["lbfgs_line_search"],
    )
    evaluations = 0

    def closure():
        nonlocal evaluations
        evaluations += 1
        lbfgs.zero_grad(set_to_none=True)
        value = objective()
        value.backward()
        return value

    lbfgs.step(closure)
    training_seconds = time.perf_counter() - started

    # Recompute every diagnostic using the final returned parameters.
    final_training_mse = residual(nodes, create_graph=False).square().mean().item()
    test_t = torch.linspace(0.0, 2.0, SETTINGS["test_points"])[:, None]
    with torch.no_grad():
        prediction = trial(test_t).ravel()
        exact = torch.exp(test_t).ravel()
        error = prediction - exact
        relative_l2 = torch.sqrt(
            torch.trapezoid(error.square(), test_t.ravel())
            / torch.trapezoid(exact.square(), test_t.ravel())
        ).item()
        max_error = error.abs().max().item()
        endpoint_error = error[[0, -1]].abs().max().item()
    rms_residual = residual(test_t, create_graph=False).square().mean().sqrt().item()
    result = {
        "seed": seed,
        "max_error": max_error,
        "relative_l2": relative_l2,
        "rms_residual": rms_residual,
        "training_mse": final_training_mse,
        "endpoint_error": endpoint_error,
        "adam_steps": SETTINGS["adam_steps"],
        "lbfgs_iterations": int(lbfgs.state[parameters[0]]["n_iter"]),
        "lbfgs_closure_evaluations": evaluations,
        "training_seconds": training_seconds,
    }
    if not all(math.isfinite(result[name]) for name in
               ("max_error", "relative_l2", "rms_residual", "training_mse",
                "endpoint_error")):
        raise RuntimeError(f"Non-finite diagnostic for seed {seed}: {result}")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    args = parser.parse_args()
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    print("Exercise 6.22: mixed delay-advance equation", flush=True)
    print("ENVIRONMENT " + json.dumps({
        "python": platform.python_version(),
        "torch": torch.__version__,
        "platform": platform.platform(),
        "torch_threads": torch.get_num_threads(),
        "torch_interop_threads": torch.get_num_interop_threads(),
    }, sort_keys=True), flush=True)
    print("SETTINGS " + json.dumps({**SETTINGS, "seeds": args.seeds},
                                  sort_keys=True), flush=True)
    for seed in args.seeds:
        print("RESULT " + json.dumps(fit(seed), sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
