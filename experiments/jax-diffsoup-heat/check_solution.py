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
from models.reference import temperature_and_gradient
from solver import make_heat_solve


def observation(case, cells, linear):
    model, plan = resolve_model(case, cells=cells, step_s=0.125)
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
    solve = make_heat_solve(
        residual,
        differential_vars=np.ones(len(y0), dtype=bool),
        dy=residual.pattern,
        dydot=residual.pattern,
        linear=linear,
        rtol=1e-9 / cells,
        atol=1e-11 / cells,
        t_span=(0.0, ts[-1]),
        saveat=ds.SaveAt(ts=ts),
    )

    def run(parameters):
        sol = solve(y0, default.at[slots].set(parameters))
        return sol.ys, sol.ok

    return run, np.asarray(default[slots]), xy, ts


def check(case, cells, linear):
    run, theta, xy, ts = observation(case, cells, linear)

    def directional(theta, tangent):
        return jax.jvp(run, (theta,), (tangent,), has_aux=True)

    evaluate = jax.jit(directional)
    grad = []
    for tangent in np.eye(len(theta)):
        values, derivative, ok = evaluate(theta, tangent)
        if not bool(ok):
            raise RuntimeError(f"{case}: diff-soup failed at cells={cells}")
        grad.append(np.asarray(derivative))
    reference, slopes = temperature_and_gradient(
        case, xy[:, 0], xy[:, 1], ts[:, None], theta
    )
    errors = np.array(
        [
            np.max(abs(np.asarray(values) - reference)),
            *(
                np.max(abs(observed - expected))
                for observed, expected in zip(grad, slopes, strict=True)
            ),
        ]
    )
    if not np.all(np.isfinite(errors)):
        raise ArithmeticError("non-finite solution or sensitivity")
    print(
        f"{case} {cells}x{cells}: temperature and parameter-gradient max errors {errors}",
        flush=True,
    )
    return errors


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=["A", "B"])
    parser.add_argument("--cells", type=int, nargs="+", default=[4, 8, 16])
    parser.add_argument("--linear", choices=["klu", "cudss"], default="klu")
    args = parser.parse_args()
    errors = [check(args.case, n, args.linear) for n in args.cells]
    for i in range(1, len(errors)):
        order = np.log(errors[i - 1] / errors[i]) / np.log(
            args.cells[i] / args.cells[i - 1]
        )
        print(
            f"{args.case} {args.cells[i - 1]} to {args.cells[i]}: observed orders {order}"
        )
        # Smooth polynomial fields on a uniform square mesh have O(h²) Q1
        # temperature error, also after differentiating these smooth fixtures.
        if np.any(order < 1.5):
            raise AssertionError("mesh refinement did not approach second order")
