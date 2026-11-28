"""Check two independent material parameter sets in one transformed heat solve."""

import jax
import numpy as np
from check_solution import observation, reference_comparison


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
