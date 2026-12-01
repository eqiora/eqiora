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

## Native CPU timing

Use a release build of the experiment checkout for performance comparisons.
Run each case and mesh in a fresh process from the experiment directory.
The default linear solve allows 1,000 iterations. Use `--max-iterations`
to measure a larger iteration allowance at the same residual tolerances.
The JSON records the setting from the resolved Plan.
For example, to reproduce the CPU affinity of the 16 × 16 GPU comparison on Linux,
run the following command.

```sh
taskset -c 0-7 python models/benchmark.py B --cells 16 --steps 16 --workers 8 --repeats 3
```

Use `--solver sparse-lu --workers 1` to time the native faer direct solver
with the same backward-Euler steps, observations and analytic error budgets.
The default solver is reference BiCGSTAB.

The JSON gives one maximum nodal error per quantity at
each of 0.25 and 0.5 s, over the interior Q1 vertices used by the JAX check.
Setup includes model compilation, mesh generation, plan resolution, initial
state and construction of one differentiation program. Construction solves
the forward trajectory at the fit's starting point (70% of each generating
parameter). Each timed call evaluates the generating parameters on that
program. This requires a fresh forward trajectory at a point distinct from
the cached default. The call then applies one unit JVP per parameter and
copies the interior temperatures and tangents to host arrays.

After timing, the benchmark compares the cached field with an explicit solve at
the starting parameters. It also checks that the timed field differs from that
cached field. The JSON records the maximum temperature change, setup, the first
evaluation at the generating point and subsequent evaluations. Peak RSS
covers the whole process. Use `--recompile-each-call` to reproduce the
control that builds a program at the generating parameters on every call.

For a speed comparison, use the same host, mesh, precision, Parameters,
observation times and output gradients. Set absolute error budgets for the
temperature and each gradient before comparing runs. The default budgets
are the experiment's finest-grid accuracy targets. Pass `--max-errors` in
temperature, conductivity, slope order (omit slope for A) to enforce tighter
or workload-specific budgets. Any budget miss outputs the errors and
exits with status 1. Adjust the native step count to reach the targets and
check both lanes against the same budgets at both times.

Use `--workers N` to set the linear solver's worker count. Omitting the
option or passing 1 selects the serial provider. Larger counts select a
run-owned Rayon pool. Each sample checks the resolved plan's placement and
worker count and the producer and verification reports for every forward
and derivative linear solve. A missing step, unexpected provider or different
worker count fails the run. The JSON records the process CPU affinity and the
validated placement for the forward solve and each Parameter's JVP.

Elapsed times also include equation assembly and trajectory differentiation.
The receipts identify the adapter and worker-pool size for each linear solve
and its convergence check. Measuring element assembly or worker utilization
requires separate instrumentation.

To check parameter recovery, run the same center-temperature fit as the
JAX backend. The optimizer holds one native program while changing the
parameters. The checks require each parameter error to fall on every
mesh refinement and finish within 5% of its generating value. To time the
complete processes as in the comparison, run these commands from the experiment
directory.

```sh
/usr/bin/time -f 'elapsed_s=%e peak_host_kib=%M' taskset -c 0-7 python fit.py A --cells 4 8 16 --linear native --workers 8 --steps 16
/usr/bin/time -f 'elapsed_s=%e peak_host_kib=%M' taskset -c 0-7 python fit.py B --cells 4 8 16 --linear native --workers 8 --steps 64
```
