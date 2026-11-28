"""Fit the authored material parameters to two manufactured temperature observations."""

import argparse

import jax
import numpy as np
from check_solution import observation, require_refinement
from models.reference import temperature_and_gradient
from scipy.optimize import least_squares


def fit(case, cells, linear, *, finest):
    run, true, xy, ts = observation(case, cells, linear)
    center = np.flatnonzero((xy == (0.5, 0.5)).all(axis=1)).item()
    target, _ = temperature_and_gradient(case, 0.5, 0.5, ts, true)

    def measure(theta):
        ys, ok = run(theta)
        return ys[:, center], ok

    @jax.jit
    def direction(theta, tangent):
        return jax.jvp(measure, (theta,), (tangent,), has_aux=True)

    # SciPy requests the residual and Jacobian at the same point separately.
    # Cache that point so both requests share the expensive time solves.
    cached = None
    directional_solves = 0

    def evaluate(theta):
        nonlocal cached, directional_solves
        if cached is None or not np.array_equal(theta, cached[0]):
            columns = []
            for e in np.eye(len(theta)):
                y, dy, ok = direction(theta, e)
                directional_solves += 1
                if not bool(ok):
                    raise RuntimeError(f"failed {case} time solve in parameter fit")
                columns.append(np.asarray(dy))
            cached = theta.copy(), np.asarray(y) - target, np.stack(columns, axis=1)
        return cached

    result = least_squares(
        lambda p: evaluate(p)[1],
        true * 0.7,
        jac=lambda p: evaluate(p)[2],
        bounds=(0.01, np.inf),
        gtol=1e-13,
        ftol=1e-13,
        xtol=1e-13,
    )
    if not result.success or np.linalg.matrix_rank(result.jac) != len(true):
        raise ArithmeticError(
            f"{case}: unidentifiable or unconverged fit: {result.message}"
        )
    error = abs(result.x - true)
    print(
        f"{case} {cells}x{cells}: estimate={result.x} truth={true} errors={error} "
        f"objective_evaluations={result.nfev} directional_solves={directional_solves}",
        flush=True,
    )
    if not np.isfinite(error).all() or (finest and np.any(error > 0.05 * abs(true))):
        raise AssertionError(f"{case} failed the 5% per-parameter recovery target")
    return error


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=["A", "B"])
    parser.add_argument("--cells", type=int, nargs="+", default=[4, 8, 16])
    parser.add_argument("--linear", choices=["klu", "cudss"], default="klu")
    args = parser.parse_args()
    require_refinement(args.cells)
    if any(n % 2 for n in args.cells):
        raise ValueError("the fitted center observation requires an even cell count")
    errors = [
        fit(args.case, n, args.linear, finest=n == args.cells[-1]) for n in args.cells
    ]
    if not np.all(np.diff(errors, axis=0) < 0):
        raise AssertionError(
            "estimated parameters did not approach the manufactured values on refinement"
        )
