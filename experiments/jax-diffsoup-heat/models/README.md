# Manufactured transient heat models

Use the development build of Eqiora. Run `python native.py` from this directory
to compile the two Eqiora sources with bundled imports, resolve a Cartesian Q1
plan, and compare the native temperature and parameter sensitivities with the
continuum fields at 0.25 s on 2 × 2, 4 × 4 and 8 × 8 meshes. Import
`resolve_model(case, cells, step_s)` to obtain the same model and plan for other
mesh sizes or time steps. The optional `parameters` mapping sets values by
source name through a model edit before the plan is resolved.

Both models occupy the unit square in metres. Capacity is 1 J/(m³ K), initial
temperature and all four boundary traces are 300 K. Below, lengths, times,
conductivities and temperature differences are expressed in metres, seconds,
W/(m K) and kelvin, respectively. Let

```text
X = x(1-x), Y = y(1-y), Φ = X Y
∂xΦ = (1-2x) Y, ΔΦ = -2(X+Y).
```

Choose temperature `T = 300 + h(t) Φ` and substitute into the balance law
`∂t T − div(k grad T) = q`. This prescribes
`q = h′ Φ − h (k ΔΦ + (∂x k) ∂xΦ)`. All initial and boundary data follow
by evaluating the same field at time zero or on an edge.

| Source | Conductivity | Amplitude | ∂T/∂a | ∂T/∂b |
| --- | --- | --- | --- | --- |
| A, imported Scalar heat law | `k=a` | `h=a t` | `t Φ` | — |
| B, authored heat law | `k=a+b x` | `h=a t+b t²` | `t Φ` | `t² Φ` |

The Eqiora Parameter names are `conductivity` for `a` and `slope` for `b`.
The default values are 1 and 0.5 W/(m K). Keep conductivity positive over
the entire square during fitting. A sensitivity includes the dependence
of the manufactured source on the same Parameters. The function
`temperature_and_gradient` evaluates these continuum references directly.

For B, measure an interior point at two distinct positive times. The two
sensitivity rows then have determinant `Φ² t₁ t₂ (t₂−t₁)`, so they identify
both Parameters. Multiple positions at only one time give proportional rows.
