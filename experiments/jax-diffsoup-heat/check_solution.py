"""Measure Q1 nodal temperature and sensitivity errors against the manufactured field."""

import argparse

import diff_soup as ds
import eqiora
import jax
import jax.numpy as jnp
import numpy as np
from adapter import HeatResidual
from check_residual import parameter_slots
from models.native import resolve_model
from models.reference import require_refinement, temperature_and_gradient
from solver import make_heat_solve


def solution_observation(case, cells, linear, *, plan_step_s=0.125, **time_options):
    """Keep the public Solution available for checks that need a step trace."""
    device = jax.devices()[0]
    if device.platform != {"klu": "cpu", "cudss": "gpu"}[linear]:
        raise RuntimeError(f"{linear} cannot run on {device}")
    model, plan = resolve_model(case, cells=cells, step_s=plan_step_s)
    export = plan._experimental_jax_heat_export()
    residual = HeatResidual(export)
    names = ("conductivity",) if case == "A" else ("conductivity", "slope")
    slots = np.array(parameter_slots(model, export, names))
    default = jnp.array([p["value"] for p in export["parameters"]])
    ts = np.array([0.25, 0.5])
    # Read the initial temperature in native vertex order and align it to
    # the DOF coordinates in the export.
    field = eqiora.State.initial(plan).fields[0]
    temperature = np.asarray(field.values("vertex"))
    if not np.all(temperature == temperature[0]):
        raise ValueError(
            "these manufactured models require a uniform initial temperature"
        )
    y0 = jnp.full(len(residual.free), temperature[0])
    xy = np.asarray(export["coordinates"])[residual.free]
    controls = {"rtol": 1e-9 / cells, "atol": 1e-11 / cells}
    controls.update(time_options)
    solve = make_heat_solve(
        residual,
        differential_vars=np.ones(len(y0), dtype=bool),
        dy=residual.pattern,
        dydot=residual.pattern,
        linear=linear,
        **controls,
        t_span=(0.0, ts[-1]),
        saveat=ds.SaveAt(ts=ts),
    )

    def run(parameters):
        return solve(y0, default.at[slots].set(parameters))

    return run, np.asarray(default[slots]), xy, ts


def observation(case, cells, linear):
    solution, theta, xy, times = solution_observation(case, cells, linear)

    def run(parameters):
        sol = solution(parameters)
        return sol.ys, sol.ok

    return run, theta, xy, times


def reference_comparison(case, theta, xy, ts, values, gradients):
    reference, slopes = temperature_and_gradient(
        case, xy[:, 0], xy[:, 1], ts[:, None], theta
    )
    maxima = []
    for observed, expected in zip(
        (values, *gradients), (reference, *slopes), strict=True
    ):
        observed = np.asarray(observed)
        if observed.shape != expected.shape or observed.dtype != np.float64:
            raise ValueError(
                f"expected float64 output at every time and free vertex {expected.shape}, "
                f"got {observed.dtype} {observed.shape}"
            )
        maxima.append(np.max(abs(observed - expected), axis=1))
    errors = np.stack(maxima, axis=1)
    if not np.all(np.isfinite(errors)):
        raise ArithmeticError("non-finite solution or sensitivity")
    limits = np.array(
        [
            0.01 * np.max(abs(reference - 300.0)),
            *(0.02 * np.max(abs(g)) for g in slopes),
        ]
    )
    return errors, limits


def check(case, cells, linear, *, finest):
    run, theta, xy, ts = observation(case, cells, linear)
    evaluate = jax.jit(lambda p, d: jax.jvp(run, (p,), (d,), has_aux=True))
    gradients = []
    for tangent in np.eye(len(theta)):
        values, derivative, ok = evaluate(theta, tangent)
        if not bool(ok):
            raise RuntimeError(f"{case}: diff-soup failed at cells={cells}")
        gradients.append(np.asarray(derivative))
    by_time, limits = reference_comparison(
        case, theta, xy, ts, np.asarray(values), gradients
    )
    errors = by_time.max(axis=0)
    print(
        f"{case} {cells}x{cells}: temperature and parameter-gradient max errors {errors}",
        flush=True,
    )
    if finest and np.any(errors > limits):
        raise AssertionError(f"finest-grid errors {errors} exceed {limits}")
    return errors


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=["A", "B"])
    parser.add_argument("--cells", type=int, nargs="+", default=[4, 8, 16])
    parser.add_argument("--linear", choices=["klu", "cudss"], default="klu")
    args = parser.parse_args()
    require_refinement(args.cells)
    errors = [
        check(args.case, n, args.linear, finest=n == args.cells[-1]) for n in args.cells
    ]
    for i in range(1, len(errors)):
        order = np.log(errors[i - 1] / errors[i]) / np.log(
            args.cells[i] / args.cells[i - 1]
        )
        print(
            f"{args.case} {args.cells[i - 1]} to {args.cells[i]}: observed orders {order}"
        )
        # Smooth polynomial fields on a uniform square mesh have O(h²) Q1
        # temperature error, also after differentiating these smooth fixtures.
        if not np.isfinite(order).all() or np.any(order < 1.5):
            raise AssertionError("mesh refinement did not approach second order")
