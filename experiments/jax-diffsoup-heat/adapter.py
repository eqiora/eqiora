"""Translate Eqiora's experimental, in-memory Q1 term tables to a JAX residual."""

import operator

import jax
import jax.numpy as jnp
import numpy as np

_BINARY = {
    "add": operator.add,
    "sub": operator.sub,
    "mul": operator.mul,
    "div": operator.truediv,
}


def _coefficient(program, points, t, theta):
    stack = []
    for op, *args in program:
        if op == "constant":
            stack.append(jnp.asarray(args[0], dtype=jnp.float64))
        elif op == "coordinate":
            stack.append(points[:, :, args[0]])
        elif op == "parameter":
            stack.append(theta[args[0]])
        elif op == "time":
            stack.append(t)
        elif op == "neg":
            stack.append(-stack.pop())
        elif op in _BINARY:
            right = stack.pop()
            stack.append(_BINARY[op](stack.pop(), right))
        else:
            raise ValueError(f"unsupported Eqiora expression operation {op!r}")
        # Native coefficient evaluation rejects an invalid intermediate, even
        # when a later operation maps infinity back to a finite value.
        result = stack[-1]
        stack[-1] = jnp.where(jnp.isfinite(result), result, jnp.nan)
    if len(stack) != 1:
        raise ValueError("expected one coefficient value from the expression")
    return jnp.broadcast_to(jnp.asarray(stack[0], dtype=jnp.float64), points.shape[:2])


class HeatResidual:
    """A reduced residual with fixed Dirichlet values lifted in native DOF order."""

    def __init__(self, export):
        if not jax.config.x64_enabled:
            raise ValueError("the heat experiment requires JAX_ENABLE_X64=1")
        self.ndofs = export["ndofs"]
        constraints = dict(export["dirichlet"])
        self.free = np.asarray(
            [i for i in range(self.ndofs) if i not in constraints], dtype=np.int32
        )
        if not len(self.free):
            raise ValueError("the heat experiment requires at least one free DOF")
        self.boundary = (
            jnp.zeros(self.ndofs, dtype=jnp.float64)
            .at[np.asarray(list(constraints), dtype=np.int32)]
            .set(np.asarray(list(constraints.values()), dtype=np.float64))
        )
        cells = np.asarray(export["cells"], dtype=np.int32)
        self.cells = jnp.asarray(cells)
        self.points = jnp.asarray(export["points"], dtype=jnp.float64)
        self.terms = [
            (
                term["input"],
                term["expr"],
                term["positive"],
                jnp.asarray(term["weights"], dtype=jnp.float64),
            )
            for term in export["terms"]
        ]
        # Every local trial can couple to every local test. Restrict indices to
        # interior unknowns before giving diff-soup the two Jacobian patterns.
        free_index = np.full(self.ndofs, -1)
        free_index[self.free] = np.arange(len(self.free))
        local = free_index[cells]
        row = np.broadcast_to(local[:, :, None], (*local.shape, local.shape[1]))
        col = row.swapaxes(1, 2)
        keep = (row >= 0) & (col >= 0)
        self.pattern = tuple(
            np.unique(np.column_stack((row[keep], col[keep])), axis=0).T
        )

    def lift(self, state, rate):
        return self.boundary.at[self.free].set(state), jnp.zeros_like(self.boundary).at[
            self.free
        ].set(rate)

    def __call__(self, t, y, ydot, theta, control=None):
        state, rate = self.lift(y, ydot)
        cells = self.cells
        inputs = {
            "state": state[cells],
            "rate": rate[cells],
            "one": jnp.ones((cells.shape[0], 1), dtype=state.dtype),
        }
        local = jnp.zeros(cells.shape, dtype=state.dtype)
        valid = jnp.asarray(True)
        for name, expr, positive, weights in self.terms:
            value = _coefficient(expr, self.points, t, theta)
            valid &= jnp.all(jnp.isfinite(value))
            if positive:
                valid &= jnp.all(value > 0)
            local += jnp.einsum("cqij,cq,cj->ci", weights, value, inputs[name])
        residual = jnp.zeros_like(state).at[cells].add(local)
        return jnp.where(valid, residual[self.free], jnp.nan)
