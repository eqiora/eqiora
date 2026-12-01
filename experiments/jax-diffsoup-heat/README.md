# JAX and diff-soup heat experiment

Stage 0 of [the draft execution RFC](https://github.com/eqiora/eqiora/pull/1893)
tests a 2D Cartesian Q1 temperature field with fixed boundary temperatures.
Run the CPU checks before collecting device timings.

Use four cells (2 by 2) to inspect individual residual entries, then 4, 8
and 16 cells per axis to check convergence at the same physical output times.
For both authored models compare the free-DOF residual and its parameter
derivative at a prescribed state against native Rust assembly. Use the
manufactured solution, its analytic gradient and synthetic observations
from that solution for accuracy and estimation. Report temperature and
gradient errors separately. Evaluate Model B with exactly the adapter used
for Model A. Inspect the term records for both exports and report any term
that requires a separate contraction or Python dispatch on the model.

The finest-mesh temperature error must be within 1% of the exact peak
temperature rise, and each sensitivity error within 2% of its own peak
magnitude over the sampled nodes and times. Both limits use the analytic
field. Require an observed order of at least 1.5 for each quantity on each
refinement, allowing for pre-asymptotic error in the second-order Q1
approximation. In the inverse problem each parameter error must shrink on
each refinement and finish within 5% of its generating value. These are
accuracy targets for this experiment.

For the performance comparison double the number of cells per axis from 16
while the workload fits on the selected device and host. Record mesh size,
precision, solver and tolerances, achieved errors, CPU thread count, cold
and warm solve-plus-gradient time, host/device transfers, and peak memory.
Synchronize outputs before stopping each timer. Compare with native CPU
threads at matched error on the largest mesh that fits the GPU. If time,
host memory or native accuracy stops the comparison earlier, report that
limit and keep the GPU speed criterion open. Compare the estimated number
of evaluations needed to recover GPU startup time with the actual number
in the parameter fit.

## Reproduce the CPU checks

Use Linux, Python 3.12 or 3.13, the repository's Rust toolchain and the
[native SUNDIALS build prerequisites](../../crates/eqiora-backend-sundials/README.md).
From the repository root, in an activated virtual environment, run:

```sh
python -m pip install 'maturin==1.15.0' 'diff-soup==1.2.0' 'jax==0.11.2' pytest
maturin develop --release --features experimental-jax-diffsoup
export JAX_PLATFORMS=cpu JAX_ENABLE_X64=1
cd experiments/jax-diffsoup-heat
python -m pytest -q
set -e
for case in A B; do
    python check_residual.py "$case" --cells 2
    python check_solution.py "$case" --cells 4 8 16 --linear klu
done
for case in A B; do
    python fit.py "$case" --cells 4 8 16 --linear klu
done
```

For timings, use a fresh process per mesh and backend, for example
`python benchmark.py B --cells 16 --linear klu`. Each sample computes a
forward trajectory with each parameter JVP. The [native CPU benchmark](models/README.md#native-cpu-timing)
reuses its forward trajectory for those JVPs. Both return the same fields.
The timing command disables the persistent compilation cache. Each sample
synchronizes all outputs, measures their transfer to the host and checks
the full float64 arrays at both times against the manufactured solution.
The report saves each warm timing, the medians, the analytic limits and
the maximum error over cold and warm calls. The archived 16×16 GPU report
contains warm medians and cold-call errors. Each warm call also passed the
limits in that run.

## Reproduce the single-GPU checks

Use the same Eqiora release build in a CUDA 12 environment with
`diff-soup[cu12]==1.2.0` and `jax==0.11.2`. Set `CUDA_VISIBLE_DEVICES`
to the allocated device before starting Python and run these checks from
the experiment directory.

```sh
set -e
export CUDA_DEVICE_ORDER=PCI_BUS_ID JAX_PLATFORMS=cuda JAX_ENABLE_X64=1
export XLA_PYTHON_CLIENT_PREALLOCATE=false
python check_solution.py A --linear cudss
python check_residual.py B --cells 2
python check_solution.py B --linear cudss
for case in A B; do
    python fit.py "$case" --linear cudss
done
```

Use `benchmark.py` with `--linear cudss` for first-call and warm timings.
The GPU report includes JAX allocator statistics and samples the process's
device memory with `nvidia-smi` every 100 ms. Short-lived peaks can fall
between samples.

## CPU results

These checks used float64, JAX 0.11.2 and diff-soup 1.2.0 (JIDA and KLU).
Temperature errors are in kelvin. Each gradient column is the maximum
absolute error in the temperature derivative with respect to the named
SI parameter, over the free nodes at 0.25 and 0.5 s.

| Model | Cells per axis | Temperature | Conductivity gradient | Slope gradient |
| --- | ---: | ---: | ---: | ---: |
| A | 4 | 1.782e-3 | 1.618e-3 | — |
| A | 8 | 4.280e-4 | 3.886e-4 | — |
| A | 16 | 1.060e-4 | 9.623e-5 | — |
| B | 4 | 2.214e-3 | 1.600e-3 | 8.560e-4 |
| B | 8 | 5.318e-4 | 3.842e-4 | 2.058e-4 |
| B | 16 | 1.317e-4 | 9.514e-5 | 5.097e-5 |

On the 2×2 mesh the maximum JAX–Rust residual differences were
`1.42e-14` (A) and `6.39e-14` (B). For the JVP compared with centered
differences of separately edited native plans the largest differences were
`2.08e-11` and `1.24e-11`. Both exports produced three records in the
same format. The state, rate and source coefficient programs had 4, 3 and
65 instructions for A and 10, 3 and 107 for B. The same adapter evaluated
all six records with one contraction.

Fitting the center temperature to the [analytic observations](models/README.md)
on the 16×16 mesh recovered A's conductivity as 0.996556 (true 1) and B's
conductivity and slope as 0.996087 and 0.499420 (true 1 and 0.5).
The absolute error fell at each refinement for every parameter. The
respective fits took 11 and 6 directional solves, starting from 70% of
the true parameters.

On the 16×16 mesh, `jax.vmap` ran Model B at two distinct pairs of
conductivity and slope in one batch on CPU with JIDA/KLU. Both temperature
fields and all four parameter derivatives met the same analytic error
targets. Perturbing any one parameter gave zero derivative in the other
sample at every free node and both output times.

At 16×16, the CPU JIDA/KLU runs each had eight logical CPUs on a shared
Xeon Gold 6346. With a fresh process per model, A took 0.944 s to set up,
7.88 s for its first full evaluation and 0.132 s per warm evaluation.
B took 0.803 s, 9.54 s and 0.290 s respectively. Peak RSS was 539 MiB for A
and 573 MiB for B. Warm times include the host results and are medians of
three repetitions. The native comparison below uses the same host.

## Single-GPU results

Both models passed the same float64 temperature, sensitivity and parameter
recovery checks on one RTX 6000 Ada with JIDA/cuDSS. The CUDA 12 run used
JAX 0.11.2, diff-soup 1.2.0, cuDSS 1.0.0.35 and driver 570.195.03.
Across 4, 8 and 16 cells per axis, observed orders ranged from 2.01 to
2.06 for temperature and every sensitivity. For B on the 2×2 mesh the
maximum GPU–Rust residual difference was `2.13e-14`. The largest difference
between a GPU parameter derivative and its native centered difference was
`1.24e-11`.

| Model, 16×16 | Max temperature error (K) | Max conductivity gradient error | Max slope gradient error | Recovered parameters (true values) |
| --- | ---: | ---: | ---: | --- |
| A | 1.060e-4 | 9.623e-5 | — | 0.996556 (1) |
| B | 1.317e-4 | 9.514e-5 | 5.097e-5 | 0.996087, 0.499420 (1, 0.5) |

![Relative errors in GPU temperatures, sensitivities and fitted parameters decrease as the mesh is refined.](gpu-heat-convergence.png)

On the same Xeon host as the CPU runs, each row below used a fresh process,
one device, eight available logical CPUs and persistent JAX compilation
caching disabled. Timings cover the same 225 free nodes and
both output times, with `rtol=6.25e-11` and `atol=6.25e-13`. The median
of three warm calls is reported both at device synchronization and after
copying the output fields and gradients back to the host.

| Model, 16×16 | Setup (s) | First call incl. copies (s) | Warm synchronized (s) | Warm incl. copies (s) | Peak host RSS (MiB) | Sampled peak device memory (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A | 1.33 | 10.35 | 0.0355 | 0.0373 | 979 | 672 |
| B | 1.54 | 12.39 | 0.0925 | 0.0941 | 1007 | 672 |

### Matched native CPU comparison

Both backends returned temperatures and every parameter derivative at 225
interior vertices at 0.25 and 0.5 s. Each row ran in a fresh process with
affinity to CPUs 0–7 on the same Xeon. Native used 16 backward-Euler steps
and reproducible BiCGSTAB. The GPU used adaptive JIDA/cuDSS. All rows
passed the same analytic error budgets at both times.

Native compiled one program at 70% of the generating parameters. Its cached
temperature field matched an explicit evaluation there. Each timed call
solved at the generating parameters and applied one JVP per parameter. The
maximum temperature difference from the cached field was 0.00940 K for A
and 0.01176 K for B. Native solver and residual-check reports confirmed the
requested worker count at every step. Assembly and independent acceptance
checks ran serially.

| 16×16 execution | A first result at generating point (s) | A warm (s) | B first result at generating point (s) | B warm (s) |
| --- | ---: | ---: | ---: | ---: |
| Native, 1 worker | 5.38 | 2.335 | 8.82 | 4.562 |
| Native, 4 workers | 5.74 | 2.852 | 10.07 | 4.978 |
| Native, 8 workers | 6.06 | 2.899 | 9.75 | 4.935 |
| RTX 6000 Ada | 11.69 | 0.0373 | 13.92 | 0.0941 |

First-result times include setup. Native setup also solves at the initial
point. Warm times are medians of three full-field calls including host
results. With eight native workers, the GPU was 77.7× faster for A and
52.4× for B on warm calls. One worker gave the fastest native warm time.
These are observations on a shared host.

For repeated full-field evaluations at the generating parameters, estimate
total time for each backend as its first-result time plus one warm median
for each subsequent call. The first count at which the GPU total is lower
is three for A and two for B against eight workers, or four and three
against one worker. For A against eight workers the estimated advantage at
the third call is only 0.09 s. These counts use both first results from the
same workload. The optimizer starts at different parameters.

![Transfer-inclusive warm solve and all gradients at 16 by 16 for a new parameter point.](cpu-gpu-16-timing.png)

An earlier native benchmark rebuilt the program every time. Another used a
program whose default trajectory still read the original parameter bindings
after a model edit. Its millisecond timings included a cached forward
trajectory. The corrected comparison checks the cached and timed fields
directly. [Original GPU measurements and native rebuild control](cpu-gpu-16-measurements.json)

### CPU performance through 64×64

Each entry is the median of three warm calls for the full temperature field
and all parameter gradients. All runs used the same eight logical CPUs and
met the same analytic error limits at both output times. Native used
16 backward-Euler steps and BiCGSTAB. The JAX path used adaptive JIDA
and the KLU sparse direct solver. These timings cover both assembly and
solution. They compare the complete methods available to a user.

| Model | Mesh | Interior vertices | Native, 1 worker (s) | Native, 8 workers (s) | JAX/KLU on CPU (s) |
| --- | --- | ---: | ---: | ---: | ---: |
| A | 16×16 | 225 | 2.335 | 2.899 | 0.153 |
| A | 32×32 | 961 | 9.81 | 11.15 | 0.569 |
| A | 64×64 | 3,969 | 37.28 | 43.94 | 2.518 |
| B | 16×16 | 225 | 4.562 | 4.935 | 0.336 |
| B | 32×32 | 961 | 16.28 | 19.70 | 1.163 |
| B | 64×64 | 3,969 | 67.61 | 74.81 | 5.087 |

One native worker finished sooner than eight throughout. Even with one
worker, the native times were about 13–17 times the JAX/KLU warm times. At
16×16, keeping the JAX residual and JIDA integrator and moving from CPU/KLU
to GPU/cuDSS reduced warm time by a further factor of 4.11 for A and
3.57 for B. The CPU/KLU first results took 9.05 and 11.60 s. Applying the
same first-result-plus-warm-median estimate as above, GPU/cuDSS overtakes
CPU/KLU on full-field calls 24 and 11, respectively. The GPU refinement below measures larger grids.

### Single-GPU refinement through 512×512

All field and gradient errors passed the analytic budgets at both output
times. The following medians include the host copies, after one cold call
per fresh process. The first-result times include mesh setup and compilation.

| Cells per axis | Model A warm (s) | Model B warm (s) | Model A first result (s) | Model B first result (s) |
| ---: | ---: | ---: | ---: | ---: |
| 32 | 0.04144 | 0.09267 | 11.66 | 15.32 |
| 64 | 0.06841 | 0.1419 | 12.81 | 15.28 |
| 128 | 0.123 | 0.2805 | 20.15 | 22.03 |
| 256 | 0.363 | 0.8035 | 51.39 | 50.98 |
| 512 | 1.483 | 3.308 | 168.7 | 170.8 |

At 512×512 both runs returned the fields at 261,121 interior vertices.
Peak sampled device use was 4,746 MiB for each. On the next doubling the
Cartesian mesher rejected the 1,050,625 vertices at its 1,000,000-vertex
decoder limit (EQ0901), before the GPU solve. The largest supported grid
in this doubling series is 512×512. The GPU's hardware capacity remains
unmeasured. [Samples, settings, memory and stop reason](gpu-scaling-measurements.json)

![Median and range of three CPU heat solve and gradient timings for JAX/KLU and one or eight native workers.](native-cpu-scaling.png)

[JAX CPU samples, fit traces and errors](jax-cpu-measurements.json)
· [Native samples, errors, worker counts and memory](native-program-measurements.json)
· [Original 32×32 rebuild control](native-32-measurements.json)
· [Reproduce the native timing](models/README.md#native-cpu-timing)

### Native linear solver control

At 16×16, one native worker ran the same 16 backward-Euler steps with two
available linear solvers. Each run used the same model, starting parameter
values, output times and analytic error limits. The reference BiCGSTAB
solver used reproducible reductions. The faer sparse LU solver used its
supported fast policy. Both solved the temperature and all sensitivities
within the limits.

| Model | BiCGSTAB warm median (s) | faer sparse LU warm median (s) |
| --- | ---: | ---: |
| A | 2.115 | 2.441 |
| B | 3.663 | 3.669 |

Switching the native linear solver alone gave similar times for B and a
higher median for A in this run. The JAX/KLU times also include a different
integrator, assembly and sensitivity implementation. This control cannot
isolate their individual costs.
[Paired samples, errors and solver selections](native-solver-16-measurements.json)

### Parameter estimation time

Each optimizer evaluation returns the two center observations and their
Jacobian at a new parameter point. The table shows cumulative time since
setup of the 16×16 fit, within a process that had already fit 4×4 and 8×8.
The GPU process started with persistent compilation caching disabled.
Each backend used the time integration settings that passed parameter
recovery on all three meshes. The first native point was its cached start.

| Model | First GPU evaluation ahead of 8 native workers | Cumulative GPU / native time there (s) | Final GPU / native evaluation time, cumulative (s) |
| --- | ---: | ---: | ---: |
| A, 11 evaluations | 5 | 11.62 / 14.28 | 11.83 / 31.40 |
| B, 3 evaluations | 1 | 14.62 / 19.57 | 14.79 / 58.11 |

For A the fourth evaluation still favored native, 11.44 s against 11.58 s
on GPU. For B the passing native fit used 64 time steps. The 16-step
setting used in full-field timings failed B's refinement check for the
slope. A passed with 16 steps. At 16×16 the native estimates were
0.996559 for A and (0.995091, 0.500744) for B. GPU estimates were 0.996556
and (0.996087, 0.499420). All of these fits reduced every parameter error
on both refinements.

The following times include process startup and all three meshes. The
new GPU process wall times were observed at one-second intervals. Times
are single runs on a shared host.

| Complete three-mesh fit | Native, 1 worker (s) | Native, 8 workers (s) | JAX/KLU on CPU (s) | JAX/cuDSS on GPU, disk cache off (s) |
| --- | ---: | ---: | ---: | ---: |
| A, conductivity | 30.68 | 35.63 | 28.20 | 65.03 |
| B, conductivity and slope | 70.11 | 79.32 | 33.17 | 47.02 |

CPU/KLU completed both whole fits fastest in these runs. Earlier GPU fits
with disk caching enabled took 36.72 s and 43.12 s. Their logs contain
whole-process times only.
[GPU evaluation traces](gpu-scaling-measurements.json) ·
[Native traces and earlier GPU fits](native-program-measurements.json) ·
[CPU/KLU fits](jax-cpu-measurements.json)

## Adapter size and upstream API

Model A uses 108 lines for the residual adapter and 65 for the solver
wrapper, including comments and blank lines. Model B adds zero lines to
either file. Both models use the public
`ImplicitProblem`, `DAEStructure`, `ResidualLinearization`,
`ResidualSparsity`, `linear.SparseTopology`, `JIDA.stock`, `SaveAt`
and `pdesolve`, and read `Solution.ys` and `Solution.ok`. The scalar ODE
test also uses `CheckpointAdjoint()`. These calls retain their signatures
as used here across [1.1.0](https://pypi.org/project/diff-soup/1.1.0/)
and [1.2.0](https://pypi.org/project/diff-soup/1.2.0/).
The release comparison covers the Python source. The numerical results
above use 1.2.0. In that version the forward JVP differentiates the
trajectory with the realized step sizes and orders held fixed, including
the [initial step](https://github.com/stmorgenstern/diff-soup/blob/bca6ae8/diff_soup/timestepping/vsvo/engines/ida/step.py#L653),
[accepted steps](https://github.com/stmorgenstern/diff-soup/blob/bca6ae8/diff_soup/timestepping/vsvo/engines/ida/complete_step.py#L258)
and [retries](https://github.com/stmorgenstern/diff-soup/blob/bca6ae8/diff_soup/timestepping/vsvo/engines/ida/failure.py#L285).
