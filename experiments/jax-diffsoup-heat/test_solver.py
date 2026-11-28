"""Verify the experiment's public diff-soup entry point on a scalar decay."""

import math

import diff_soup as ds
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from solver import make_heat_solve


@pytest.mark.parametrize("reverse", [False, True], ids=["forward", "reverse"])
def test_decay_parameter_and_gradient(reverse):
    # y' = -theta*y, y(0)=2. The slope and its sensitivity are both nonzero.
    t_end = 0.4
    parameter = 1.25
    expected = 2 * math.exp(-parameter * t_end)
    expected_gradient = -t_end * expected
    solve = make_heat_solve(
        lambda t, y, ydot, theta, control: ydot + theta * y,
        differential_vars=[True],
        dy=([0], [0]),
        dydot=([0], [0]),
        t_span=(0.0, t_end),
        saveat=ds.SaveAt(t1=True),
        adjoint=ds.CheckpointAdjoint() if reverse else None,
        linear="klu",
        rtol=1e-9,
        atol=1e-11,
    )
    y0 = jnp.array([2.0])

    def observe(theta):
        sol = solve(y0, theta)
        return sol.ys[-1, 0], sol.ok

    theta = jnp.asarray(parameter)
    if reverse:
        (value, ok), gradient = jax.value_and_grad(observe, has_aux=True)(theta)
    else:
        value, gradient, ok = jax.jvp(
            observe, (theta,), (jnp.ones_like(theta),), has_aux=True
        )
    assert bool(ok)
    # Decimal accuracy targets relative to the exact exponential and derivative.
    np.testing.assert_allclose(value, expected, rtol=1e-6, atol=0)
    np.testing.assert_allclose(gradient, expected_gradient, rtol=1e-5, atol=0)
