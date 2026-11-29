"""Fit the authored material parameters to two manufactured temperature observations."""

import argparse
import json
from time import perf_counter

import numpy as np
from models.reference import require_refinement, temperature_and_gradient
from scipy.optimize import least_squares


def jax_measurement(case, cells, linear):
    import jax

    # Charge compilation to this fit even when earlier solution checks used a disk cache.
    jax.config.update("jax_enable_compilation_cache", False)
    from check_solution import observation

    run, true, xy, ts = observation(case, cells, linear)
    print(
        f"{case} {cells}x{cells}: JIDA/{linear} device={jax.devices()[0].device_kind} "
        f"persistent_compilation_cache_enabled={jax.config.jax_enable_compilation_cache}",
        flush=True,
    )
    center = np.flatnonzero((xy == (0.5, 0.5)).all(axis=1)).item()

    def measure(theta):
        ys, ok = run(theta)
        return ys[:, center], ok

    @jax.jit
    def direction(theta, tangent):
        return jax.jvp(measure, (theta,), (tangent,), has_aux=True)

    def measure_point(theta):
        columns = []
        for e in np.eye(len(theta)):
            y, dy, ok = direction(theta, e)
            if not bool(ok):
                raise RuntimeError(f"failed {case} time solve in parameter fit")
            columns.append(np.asarray(dy))
        return np.asarray(y), np.stack(columns, axis=1)

    return true, ts, measure_point


def native_measurement(case, cells, workers, steps):
    import eqiora
    from models.native import check_program_default, check_receipts, material_defaults, resolve_model

    if steps < 2 or steps % 2:
        raise ValueError("native steps must be positive and even to return both observations")
    target = material_defaults(case)
    names = tuple(target)
    true = np.array(tuple(target.values()))
    ts = np.array([0.25, 0.5])
    initial = dict(zip(names, true * 0.7, strict=True))
    model, plan = resolve_model(case, cells, ts[-1] / steps, initial, workers=workers)
    field = model.field("definition.temperature")
    entities = plan.field_coefficient_entities(field)
    if any(dimension != 0 for dimension, _ in entities):
        raise ValueError("the fitted temperature must use Q1 vertex coefficients")
    xy = plan.mesh.coordinates[[index for _, index in entities]]
    center = np.flatnonzero((xy == (0.5, 0.5)).all(axis=1)).item()
    program = eqiora.diff.compile(
        plan, inputs=[model.parameter(name) for name in names], outputs=[field],
        state=eqiora.State.initial(plan), steps=steps, output_steps=(steps // 2, steps),
    )
    check_program_default(program, initial.values())
    provider = "eqiora.rayon" if workers > 1 else "eqiora.host.serial"
    np.testing.assert_allclose(program.outputs[0].sample_times_s, ts, rtol=0,
                               atol=steps * np.finfo(float).eps)

    def measure_point(theta):
        evaluation = program.evaluate(tuple(theta))
        np.testing.assert_array_equal(evaluation.point, theta)
        results = [evaluation.jvp(tuple(d)) for d in np.eye(len(theta))]
        check_receipts(results, names, steps, provider, workers)
        return (np.asarray(results[0].output[0][:, center]),
                np.column_stack([r.tangent[0][:, center] for r in results]))

    return true, ts, measure_point


def fit(case, cells, linear, *, finest, workers=None, steps=None):
    start = perf_counter()
    if linear == "native":
        true, ts, measure_point = native_measurement(case, cells, 1 if workers is None else workers,
                                                    64 if steps is None else steps)
    else:
        if workers is not None or steps is not None:
            raise ValueError("workers and steps apply to the native fit")
        true, ts, measure_point = jax_measurement(case, cells, linear)
    target, _ = temperature_and_gradient(case, 0.5, 0.5, ts, true)

    # SciPy requests the residual and Jacobian separately at the same point.
    cached = None
    evaluation_elapsed_s = []
    directional_solves = 0

    def evaluate(theta):
        nonlocal cached, directional_solves
        if cached is None or not np.array_equal(theta, cached[0]):
            y, jac = measure_point(theta)
            cached = theta.copy(), y - target, jac
            directional_solves += len(theta)
            evaluation_elapsed_s.append(perf_counter() - start)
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
        f"objective_evaluations={result.nfev} directional_solves={directional_solves} "
        f"first_evaluation_s={evaluation_elapsed_s[0]:.6f} fit_elapsed_s={perf_counter() - start:.6f} "
        f"evaluation_elapsed_s={json.dumps([round(t, 6) for t in evaluation_elapsed_s])}",
        flush=True,
    )
    if not np.isfinite(error).all() or (finest and np.any(error > 0.05 * abs(true))):
        raise AssertionError(f"{case} failed the 5% per-parameter recovery target")
    return error


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=["A", "B"])
    parser.add_argument("--cells", type=int, nargs="+", default=[4, 8, 16])
    parser.add_argument("--linear", choices=["klu", "cudss", "native"], default="klu")
    parser.add_argument("--workers", type=int, help="native linear solver workers")
    parser.add_argument("--steps", type=int, help="native backward-Euler steps to 0.5 s (default 64)")
    args = parser.parse_args()
    require_refinement(args.cells)
    if any(n % 2 for n in args.cells):
        raise ValueError("the fitted center observation requires an even cell count")
    errors = [
        fit(args.case, n, args.linear, finest=n == args.cells[-1], workers=args.workers, steps=args.steps)
        for n in args.cells
    ]
    if not np.all(np.diff(errors, axis=0) < 0):
        raise AssertionError(
            "estimated parameters did not approach the manufactured values on refinement"
        )
