"""Verify the checkpoint adjoint of the two temperatures used in the heat fit."""

import argparse
import json
from importlib.metadata import version

import diff_soup as ds
import jax
import jax.numpy as jnp
import numpy as np

from check_solution import reference_comparison, solution_observation


def measure(case, cells):
    solve, true, xy, times = solution_observation(
        case, cells, "klu", adjoint=ds.CheckpointAdjoint()
    )
    parameters = 0.7 * true  # The optimizer's starting point.
    center = np.flatnonzero((xy == (0.5, 0.5)).all(axis=1)).item()

    def weighted_observation(p, weights):
        sol = solve(p)
        return jnp.dot(weights, sol.ys[:, center]), (sol.ok, sol.valid_count, sol.ts)

    # One reverse sweep per observation gives a row of the Jacobian
    # with respect to every material parameter.
    evaluate = jax.jit(jax.value_and_grad(weighted_observation, has_aux=True))
    temperatures = []
    rows = []
    for weights in np.eye(len(times)):
        ((value, (ok, count, reported_times)), gradient) = jax.device_get(
            evaluate(parameters, weights)
        )
        if not ok or count != len(times):
            raise RuntimeError(f"{case} {cells}x{cells}: incomplete reverse-mode heat solve")
        np.testing.assert_array_equal(reported_times, times)
        if value.shape != () or gradient.shape != parameters.shape:
            raise ValueError("expected one temperature and one derivative per parameter")
        temperatures.append(value)
        rows.append(gradient)

    values = np.asarray(temperatures)
    jacobian = np.stack(rows)
    by_time, limits = reference_comparison(
        case, parameters, xy[[center]], times, values[:, None],
        [column[:, None] for column in jacobian.T],
    )
    return {
        "cells_per_axis": cells,
        "parameters": parameters.tolist(),
        "output_times_s": times.tolist(),
        "center_temperature_K": values.tolist(),
        "center_parameter_jacobian": jacobian.tolist(),
        "absolute_errors_by_time": by_time.tolist(),
        "absolute_error_limits": limits.tolist(),
    }


def check(case):
    meshes = (4, 8, 16)
    runs = [measure(case, cells) for cells in meshes]
    errors = np.array([np.max(row["absolute_errors_by_time"], axis=0) for row in runs])
    orders = np.log2(errors[:-1] / errors[1:])
    if not np.isfinite(orders).all() or np.any(orders < 1.5):
        raise ArithmeticError(f"{case}: reverse-mode refinement orders {orders}")
    if np.any(errors[-1] > runs[-1]["absolute_error_limits"]):
        raise ArithmeticError(f"{case}: finest-grid temperature or gradient exceeded its limit")
    return {
        "case": case, "diff_soup": version("diff-soup"), "jax": version("jax"),
        "device": jax.devices()[0].platform, "solver": "JIDA/klu",
        "adjoint": "CheckpointAdjoint", "runs": runs, "observed_orders": orders.tolist(),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=("A", "B"))
    print(json.dumps(check(parser.parse_args().case), allow_nan=False))
