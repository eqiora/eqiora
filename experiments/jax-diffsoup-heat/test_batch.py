"""Check two independent material parameter sets in one transformed heat solve."""

import jax
import numpy as np
import pytest
from check_solution import observation, reference_comparison
from models.reference import temperature_and_gradient


def test_vmapped_temperature_and_parameter_gradients():
    run, _, xy, ts = observation("B", cells=16, linear="klu")
    parameters = np.array([[0.75, 0.625], [1.25, 0.25]])
    batch = jax.vmap(run)
    evaluate = jax.jit(lambda p, d: jax.jvp(batch, (p,), (d,), has_aux=True))

    # Perturb one parameter in one sample. Only that sample can respond.
    for sample, theta in enumerate(parameters):
        gradients = []
        for param in range(len(theta)):
            direction = np.zeros_like(parameters)
            direction[sample, param] = 1
            values, tangent, ok = jax.device_get(evaluate(parameters, direction))
            assert ok.shape == (len(parameters),) and ok.all()
            assert values.shape == tangent.shape == (len(parameters), len(ts), len(xy))
            np.testing.assert_array_equal(
                tangent[np.arange(len(parameters)) != sample], 0
            )
            gradients.append(tangent[sample])
        errors, limits = reference_comparison(
            "B", theta, xy, ts, values[sample], gradients
        )
        assert (errors <= limits).all(), (sample, errors, limits)


def test_reference_requires_the_complete_float64_field_and_each_gradient():
    xy = np.array([[0.25, 0.5], [0.75, 0.5]])
    ts, theta = np.array([0.25, 0.5]), np.array([1.0, 0.5])
    field, gradients = temperature_and_gradient("B", *xy.T, ts[:, None], theta)
    errors, _ = reference_comparison("B", theta, xy, ts, field, gradients)
    np.testing.assert_array_equal(errors, np.zeros((2, 3)))

    # The exact values at these mirror vertices coincide. Broadcasting a
    # single vertex would give zero error even though a vertex is missing.
    for i, value in enumerate((field, *gradients)):
        for incomplete in (value[:, :1], value[:1], value.astype(np.float32)):
            outputs = [field, *gradients]
            outputs[i] = incomplete
            with pytest.raises(ValueError, match="float64 output at every time and free vertex"):
                reference_comparison("B", theta, xy, ts, outputs[0], outputs[1:])
