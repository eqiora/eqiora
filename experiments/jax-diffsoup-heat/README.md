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

The table below measures 16×16 on one Linux Xeon Gold 6346 host with a
release build and a fresh process per row. Each process could use eight
logical CPUs. Native backward Euler took 16 steps and its linear solves
reported one worker. Both paths met the above error budgets at both
observation times. A warm time is the median of three repetitions, including
the host results. Other work was active on this shared host.

| Model | CPU path | Setup (s) | First solve and gradients (s) | Warm (s) | Peak RSS (MiB) |
| --- | --- | ---: | ---: | ---: | ---: |
| A | Native serial | 0.078 | 2.70 | 2.68 | 51 |
| A | JIDA/KLU | 0.944 | 7.88 | 0.132 | 539 |
| B | Native serial | 0.059 | 4.62 | 4.56 | 51 |
| B | JIDA/KLU | 0.803 | 9.54 | 0.290 | 573 |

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

The native release ran the same models on the same Xeon, with CPU affinity
0–7 and a fresh process per row. Each calculation returned the temperatures
and all conductivity derivatives at 225 interior vertices at 0.25 and 0.5 s.
All rows met the same analytic error budgets at both times. The native path
used 16 backward-Euler steps and reproducible BiCGSTAB. The GPU used
adaptive JIDA/cuDSS. The time includes finite element assembly on the CPU
path and copying the returned fields to the host on the GPU path.

| Model | CPU workers | Setup (s) | First solve + gradients (s) | Warm median (s) | Peak host RSS (MiB) | GPU warm speed ratio | GPU break-even (evaluations) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A | 1 | 0.067 | 3.214 | 2.792 | 70.7 | 74.8× | 5 |
| A | 4 | 0.068 | 3.028 | 3.336 | 70.0 | 89.4× | 4 |
| A | 8 | 0.097 | 3.623 | 3.435 | 69.7 | 92.0× | 4 |
| B | 1 | 0.054 | 5.703 | 5.360 | 69.9 | 56.9× | 3 |
| B | 4 | 0.065 | 5.900 | 6.206 | 69.4 | 65.9× | 3 |
| B | 8 | 0.064 | 6.149 | 6.010 | 69.3 | 63.8× | 3 |

One CPU worker was fastest for both models at this size. Each threaded
forward solve, sensitivity solve and solver residual check reported the
requested Rayon pool size at every step. Element assembly and independent
acceptance checks ran serially. All three native placements produced
identical maximum errors at both times. All timings are observations on
a shared host. [Per-run times, errors, placements and memory](cpu-gpu-16-measurements.json)

![Median transfer-inclusive solve and gradient times at 16 by 16, in seconds, for one, four and eight native workers and one GPU.](cpu-gpu-16-timing.png)

Break-even is the first integer number of evaluations at which the GPU's
total time is at most the CPU's. Each total includes setup, the first call
and one warm median for each subsequent evaluation. With eight workers this
gives four evaluations for A and three for B. The fits used 11 and three
evaluations respectively. A clears the RFC's requirement to recover startup
cost *before* the last evaluation. B reaches estimated parity at the length
of its fit. The fits return center temperatures, so applying the full-field
benchmark to them is an estimate. The speed ratio compares warm times only.

At 32×32, native Rust with eight workers and the same 16 steps returned
temperatures and all gradients at 961 interior vertices within the same
error budgets. Warm medians were 13.57 s for A and 24.55 s for B.
[Native 32×32 measurements](native-32-measurements.json)

The largest mesh timed on both paths so far is 16×16. The device-fit limit
remains unmeasured. [Reproduce the native timing](models/README.md#native-cpu-timing)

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
