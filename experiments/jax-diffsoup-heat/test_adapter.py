import jax
import jax.numpy as jnp
import numpy as np
from adapter import HeatResidual, _coefficient


def test_shared_node_and_dirichlet_lift_in_residual_and_jvp():
    # Two unit segments with linear basis. Each contributes (1, -1; -1, 1)
    # to stiffness, (2, 1; 1, 2)/6 to mass and (1, 1)/2 to a uniform load.
    def term(name, matrix, expr, positive=False):
        return {
            "input": name,
            "weights": np.tile(np.array(matrix)[None, None, :, :], (2, 1, 1, 1)),
            "expr": expr,
            "positive": positive,
        }

    residual = HeatResidual(
        {
            "ndofs": 3,
            "cells": [[0, 1], [1, 2]],
            "points": [[[0.5]], [[1.5]]],
            "dirichlet": [[0, 5.0], [2, 7.0]],
            "terms": [
                term(
                    "state",
                    [[1, -1], [-1, 1]],
                    [["parameter", 0], ["coordinate", 0], ["add"]],
                    True,
                ),
                term("rate", np.array([[2, 1], [1, 2]]) / 6, [["constant", 1]]),
                term("one", [[-0.5], [-0.5]], [["time"]]),
            ],
        }
    )

    def evaluate(theta):
        return residual(3.0, jnp.array([10.0]), jnp.array([6.0]), theta)

    # 5*(theta+0.5) + 3*(theta+1.5) + 2*6/3 - 3
    value, tangent = jax.jit(lambda p: jax.jvp(evaluate, (p,), (jnp.ones_like(p),)))(
        jnp.array([2.0])
    )
    np.testing.assert_allclose(value, [24.0])
    np.testing.assert_allclose(tangent, [8.0])
    assert np.isnan(evaluate(jnp.array([-1.0]))).all()


def test_reciprocal_of_overflow_cannot_hide_an_invalid_coefficient():
    program = [["constant", 1.0], ["constant", 1.0], ["parameter", 0], ["div"], ["div"]]
    evaluate = jax.jit(
        lambda theta: _coefficient(program, jnp.zeros((1, 1, 2)), 0.0, theta)
    )
    np.testing.assert_allclose(evaluate(jnp.array([2.0])), [[2.0]])
    assert np.isnan(evaluate(jnp.array([0.0]))).all()
