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
threads at matched error. GPU speed counts toward adoption only if the warm
GPU run is faster on the largest measured common mesh. Divide extra startup
time by warm time saved per solve and compare that break-even count with the
actual number of solves in the parameter fit. Record a failure when the
native CPU path cannot reach a comparable error or the comparison runs out
of resources. Each result applies to its measured workload.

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
The first-call
and median warm timings include returning both observation fields and
their gradients to the host. The report also gives timings before that
copy, setup time, peak process RSS and the achieved errors at each output
time.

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

Both backends retained their compiled program across parameter evaluations.
Each timing includes the forward solve and every parameter derivative at 225
interior vertices and both observation times. Both ran in fresh processes
with affinity to CPUs 0–7 on the same Xeon, and both met the analytic
temperature and gradient budgets. Native used 16 backward-Euler steps and
reproducible BiCGSTAB. On the GPU, adaptive JIDA/cuDSS synchronized and
returned the fields to the host.

Native setup includes the mandatory forward solve at the fit's starting
parameters (70% of the generating values). Each timed call evaluated the
generating point, which requires a new trajectory. The first-result column
includes setup. Each warm column is the median of three further calls.

| 16×16 execution | A first result (s) | A warm (ms) | B first result (s) | B warm (ms) |
| --- | ---: | ---: | ---: | ---: |
| Native, 1 worker | 2.60 | 4.89 | 4.48 | 16.59 |
| Native, 4 workers | 3.01 | 15.62 | 4.85 | 60.00 |
| Native, 8 workers | 3.01 | 19.58 | 5.01 | 70.26 |
| RTX 6000 Ada | 11.69 | 37.32 | 13.92 | 94.14 |

The GPU has a higher first-result time and a higher warm time at this
size for both models. With these timings there is no finite GPU break-even
count, including for fits of 11 evaluations (A) and three (B). These are
full-field timings. The optimizer observes only the center temperatures.
One native worker gave the lowest warm time for both models. At each step
the forward and sensitivity solver reports and their residual checks
confirmed the requested worker count. Element assembly and independent
acceptance checks ran serially.

The native optimizer also varied the parameters on a single retained
program. With the benchmark's 16 time steps, both 16×16 fits recovered
every parameter within 1%, but B's absolute slope error rose from 0.00285
at 8×8 to 0.00468 at 16×16. This failed the per-refinement recovery
criterion. With 64 time steps, each parameter error fell across 4×4, 8×8
and 16×16. The finest estimates were 0.996557 for A and (0.995091, 0.500744)
for B, after three evaluations each. The timing table uses 16 steps.

![Warm solve and all gradients on the 16 by 16 mesh, including host results.](cpu-gpu-16-timing.png)

The earlier comparison rebuilt the native differentiation program at every
call. Repeating that control on the same native binary took 2.89 s for A
and 4.86 s for B per warm eight-worker evaluation. This accounts for the
previous estimate of a GPU advantage in repeated parameter evaluation.
[Original GPU measurements and native rebuild control](cpu-gpu-16-measurements.json)

At 32×32, eight native workers returned temperatures and all sensitivities
at 961 interior vertices within the same budgets. The first results took
11.02 s (A) and 19.23 s (B), with warm medians of 61.33 ms and 215.87 ms.
16×16 remains the largest common measured mesh. The device-fit limit is
open. [Native timing samples, accuracy, placement and memory](native-program-measurements.json)
· [Original 32×32 rebuild control](native-32-measurements.json)
· [Reproduce the native timing](models/README.md#native-cpu-timing)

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
