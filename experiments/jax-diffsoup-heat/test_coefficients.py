"""Compare the coefficient programs with native evaluation before contraction."""

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from adapter import _BINARY, _coefficient
from models.native import resolve_model


@pytest.mark.parametrize(
    "case,parameters",
    [("A", {"conductivity": 1.25}), ("B", {"conductivity": 1.25, "slope": 0.25})],
)
def test_each_coefficient_operation_at_shared_quadrature_points(case, parameters):
    _, plan = resolve_model(case, cells=2, step_s=0.125, parameters=parameters)
    export = plan._experimental_jax_heat_export()
    for name, value in parameters.items():
        (row,) = (p for p in export["parameters"] if name in p["names"])
        assert row["shape"] == [] and row["value"] == value
        assert row["id"] == plan.model.parameter(name).id
    terms = export["terms"]
    assert {t["input"] for t in terms} == {"rate", "one", "state"}
    operations = {op[0] for term in terms for op in term["expr"]}
    assert operations == {
        "constant",
        "coordinate",
        "time",
        "parameter",
        "neg",
        *_BINARY,
    }
    points = jnp.asarray(export["points"])
    theta = jnp.array([p["value"] for p in export["parameters"]])
    evaluators = [jax.jit(partial(_coefficient, term["expr"])) for term in terms]
    for time in (0.125, 0.375):
        native = plan._experimental_jax_heat_native_coefficients(time)
        for term, evaluate, reference in zip(terms, evaluators, native, strict=True):
            program = term["expr"]
            actual = np.asarray(evaluate(points, time, theta))
            expected = np.asarray(reference)
            assert actual.shape == expected.shape == points.shape[:2]
            assert np.isfinite(expected).all() and np.isfinite(actual).all()
            scale = max(1.0, np.abs(expected).max())
            np.testing.assert_allclose(
                actual,
                expected,
                rtol=0,
                atol=len(program) * np.finfo(float).eps * scale,
            )
