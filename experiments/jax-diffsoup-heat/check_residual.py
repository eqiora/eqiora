"""Compare free-DOF residuals and parameter derivatives before a solve."""

import argparse

import jax
import jax.numpy as jnp
import numpy as np
from adapter import HeatResidual
from models.native import resolve_model


def parameter_slots(model, export, names):
    slots = {row["id"]: i for i, row in enumerate(export["parameters"])}
    return [slots[model.parameter(name).id] for name in names]


def check(case, cells):
    names = ("conductivity",) if case == "A" else ("conductivity", "slope")
    model, plan = resolve_model(case, cells=cells, step_s=0.125)
    export = plan._experimental_jax_heat_export()
    residual = HeatResidual(export)
    theta = np.array([row["value"] for row in export["parameters"]])
    slots = parameter_slots(model, export, names)
    points = np.array(export["coordinates"])[residual.free]
    x, y = points.T
    # An off-solution state makes sign and source errors observable even on
    # the 2x2 mesh where there is only one interior residual equation.
    state = 300.0 + 11 * x * (1 - y)
    rate = 2.0 + x + y
    t = 0.375
    full_state, full_rate = map(np.asarray, residual.lift(state, rate))

    def native(sample):
        return np.array(
            sample._experimental_jax_heat_native_residual(t, full_state, full_rate)
        )[residual.free]

    def evaluate(parameters):
        return residual(t, state, rate, parameters)

    actual = np.asarray(jax.jit(evaluate)(theta))
    expected = native(plan)
    if not (np.isfinite(actual).all() and np.isfinite(expected).all()):
        raise ArithmeticError("nonfinite JAX or native residual")
    # Cell contractions subtract O(300 K) terms. Budget rounding against
    # those operands rather than assuming a small residual implies small terms.
    scale = max(
        1.0, np.linalg.norm(full_state, np.inf), np.linalg.norm(expected, np.inf)
    )
    rounding = 256 * np.finfo(float).eps * scale
    np.testing.assert_allclose(actual, expected, rtol=0.0, atol=rounding)
    errors = []
    for name, index in zip(names, slots, strict=True):
        tangent = jnp.zeros_like(theta).at[index].set(1.0)
        _, derivative = jax.jvp(evaluate, (jnp.asarray(theta),), (tangent,))
        # Both fixtures have at most quadratic dependence on each individual
        # Parameter at fixed state and rate. Centered differences are exact in
        # exact arithmetic. A binary step avoids needless cancellation.
        h = 1 / 256

        def perturbed(name, index, delta):
            _, modified = resolve_model(
                case, cells, 0.125, parameters={name: theta[index] + delta}
            )
            return native(modified)

        finite_difference = (perturbed(name, index, h) - perturbed(name, index, -h)) / (
            2 * h
        )
        if not (np.isfinite(derivative).all() and np.isfinite(finite_difference).all()):
            raise ArithmeticError(f"nonfinite residual derivative for {name}")
        np.testing.assert_allclose(
            derivative, finite_difference, rtol=0.0, atol=rounding / h
        )
        errors.append(float(np.max(np.abs(derivative - finite_difference))))
    print(
        f"{case} {cells}x{cells}: residual_max_error={max(abs(expected - actual)):.3g} "
        f"parameter_derivative_max_errors={errors}"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=["A", "B"])
    parser.add_argument("--cells", type=int, default=2)
    args = parser.parse_args()
    check(args.case, args.cells)
