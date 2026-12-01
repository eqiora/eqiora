"""Bind the experiment's exported residual and sparse patterns to diff-soup."""

import diff_soup as ds
import jax
import numpy as np
from diff_soup.linear import SparseTopology


def make_heat_solve(
    residual,
    *,
    differential_vars,
    dy,
    dydot,
    linear,
    rtol,
    atol,
    t_span,
    saveat,
    adjoint=None,
    **step_options,
):
    """Prepare a JIDA solve of F(t, y, ydot, theta, control) = 0.

    The two COO patterns cover all possible nonzeros of the state and slope
    Jacobians, including entries that vanish at the initial parameter point.
    Pass the mesh and its patterns once, then call solve(y0, theta) for each
    parameter point. Inspect Solution.ok before consuming Solution.ys.
    """
    if not jax.config.x64_enabled:
        raise ValueError("The heat experiment needs JAX_ENABLE_X64=1")
    roles = np.asarray(differential_vars)
    if roles.ndim != 1 or roles.size == 0 or roles.dtype != np.bool_:
        raise ValueError("differential_vars must be a nonempty boolean vector")

    def topology(pattern):
        rows, cols = map(np.asarray, pattern)
        for indices in (rows, cols):
            if (
                indices.ndim != 1
                or indices.dtype.kind not in "iu"
                or np.any(indices < 0)
                or np.any(indices >= roles.size)
            ):
                raise ValueError(
                    "Jacobian indices must be integer vectors within DOF bounds"
                )
        if rows.shape != cols.shape:
            raise ValueError("Jacobian row and column counts differ")
        return SparseTopology(rows=rows, cols=cols, n_dofs=roles.size)

    problem = ds.ImplicitProblem(
        residual=residual,
        structure=ds.DAEStructure(differential_vars=roles),
        linearization=ds.ResidualLinearization(
            sparsity=ds.ResidualSparsity(dy=topology(dy), dydot=topology(dydot))
        ),
    )
    solver = ds.JIDA.stock(linear=linear, rtol=rtol, atol=atol)

    def solve(y0, theta):
        return ds.pdesolve(
            problem, solver, t_span, y0, theta=theta, saveat=saveat, adjoint=adjoint,
            **step_options,
        )

    return solve
