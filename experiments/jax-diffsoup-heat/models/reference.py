"""Manufactured continuum temperatures in K, with all arguments in coherent SI."""

from itertools import pairwise


def require_refinement(cells):
    if len(cells) < 2 or min(cells) < 2 or any(b <= a for a, b in pairwise(cells)):
        raise ValueError(
            "refinement requires two or more strictly increasing mesh sizes ≥ 2"
        )


def temperature_and_gradient(case, x, y, time_s, parameters):
    """Evaluate the exact point temperature and its parameter partials, in input order."""
    shape = x * (1 - x) * y * (1 - y)
    if case == "A":
        (conductivity,) = parameters
        return 300 + conductivity * time_s * shape, (time_s * shape,)
    if case == "B":
        conductivity, slope = parameters
        return (
            300 + time_s * (conductivity + slope * time_s) * shape,
            (time_s * shape, time_s**2 * shape),
        )
    raise ValueError(f"Unknown manufactured heat problem {case!r}.")
