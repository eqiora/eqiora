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
    python check_adjoint.py "$case"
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

To reproduce the completed full-field measurements, start a separate process
for each model and mesh on the allocated GPU.

```sh
set -e
for cells in 32 64 128 256 512; do
    for case in A B; do
        python benchmark.py "$case" --cells "$cells" --linear cudss --repeats 3
    done
done
```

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

The CPU checkpoint adjoint recovered the parameter derivatives of the two
center temperatures used in each fit. At the optimizer's starting point,
one reverse sweep per observation returned a derivative for every material
parameter. Across 4×4, 8×8 and 16×16, temperatures and derivatives
converged to the analytic values with observed orders from 2.01 to 2.06.
For B at 0.5 s on the finest grid, the two derivatives were 0.031345
and 0.015677, compared with 0.03125 and 0.015625 from the manufactured
solution. [Reverse-mode measurements](cpu-adjoint-measurements.json)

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

### Full-field performance as the mesh grows

Each time is the median of three warm evaluations in seconds, including
the full temperature field and every parameter gradient on the host.
Every reported evaluation met the same analytic error limits at 0.25 and
0.5 s. A dash marks a configuration without a measurement. Each fresh
process ran on eight logical CPUs of the same Xeon. Runs through 128×128
used CPUs 0–7. Native used 16 backward-Euler
steps with BiCGSTAB. JAX used adaptive JIDA with KLU on CPU or cuDSS on GPU.

| Model | Mesh | Interior vertices | Native, 1 worker (s) | Native, 8 workers (s) | JAX CPU/KLU (s) | JAX GPU/cuDSS (s) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| A | 16×16 | 225 | 2.335 | 2.899 | 0.1534 | 0.03732 |
| A | 32×32 | 961 | 9.805 | 11.15 | 0.5688 | 0.04144 |
| A | 64×64 | 3,969 | 37.28 | 43.94 | 2.518 | 0.06841 |
| A | 128×128 | 16,129 | 150.8 | 165.1 | 7.038 | 0.123 |
| A | 256×256 | 65,025 | — | — | — | 0.363 |
| A | 512×512 | 261,121 | — | 3688 | — | 1.483 |
| B | 16×16 | 225 | 4.562 | 4.935 | 0.336 | 0.09414 |
| B | 32×32 | 961 | 16.28 | 19.7 | 1.163 | 0.09267 |
| B | 64×64 | 3,969 | 67.61 | 74.81 | 5.087 | 0.1419 |
| B | 128×128 | 16,129 | 260.2 | 284.1 | 15.93 | 0.2805 |
| B | 256×256 | 65,025 | — | — | — | 0.8035 |
| B | 512×512 | 261,121 | — | — | — | 3.308 |

At 128×128 the GPU took 0.123 s for A and 0.281 s for B,
compared with 165.1 s and 284.1 s for eight native workers. One native worker finished sooner than eight on all four
jointly tested meshes for both models. On the eight-worker runs the
linear solves and their residual verification reported eight workers at
every step. Across the complete native B benchmark, Linux process CPU
time divided by elapsed wall time gave 1.23 logical CPUs on average
with eight workers and 1.00 with one. This includes serial assembly,
setup and acceptance checks. It does not isolate any one operation.

At 512×512 the first GPU result took 168.7 s for A and 170.8 s for B,
including mesh setup and compilation. Both processes peaked at 4,746 MiB
of sampled GPU memory. The next doubling requested 1,050,625 vertices.
Eqiora stopped before the GPU solve at its 1,000,000-vertex decoder limit
(EQ0901).

The native 512×512 runs used eight workers on separate eight-core sets of the
same Xeon (CPUs 8–15 for A and 24–31 for B). GPU runs used CPUs 0–7. The two
native runs overlapped on this shared host.

At 512×512, model A took 3,688.2 s per warm native evaluation at a
1,000-iteration limit. The GPU took 1.483 s including host copies. Both met
the temperature and sensitivity limits at both output times. From launch
through the last OS sample, 0.2 s before exit notification, model A used an
average of 1.27 logical CPUs.

The 1,000-iteration native run for model B reached its limit while computing
the initial trajectory. The raw file gives its final residual and target.

Model B has an outstanding 512×512 native measurement with a 2,000-iteration
limit. The relative and absolute residual tolerances are unchanged.

At 16×16 both heat models accepted BiCGSTAB with identity preconditioning on
eight workers and passed the temperature and sensitivity checks. Both Jacobi
requests required a complete diagonal that the transient plan did not
establish. Conjugate gradients with identity required a matrix property beyond
the plan's general classification.
[Largest-mesh native measurements and solver choices](native-gpu-capacity-measurements.json)

The measurements establish a lower bound on device capacity. The RFC's
speed comparison at the largest grid the GPU can solve remains open.

![Warm solve and all parameter gradients versus cells per side for native CPU workers, JAX on CPU and JAX on GPU.](native-cpu-scaling.png)

[GPU scaling and fit traces](gpu-scaling-measurements.json) ·
[128×128 CPU samples and process CPU times](cpu-128-measurements.json) ·
[Earlier JAX CPU samples](jax-cpu-measurements.json) ·
[Earlier native samples](native-program-measurements.json) ·
[32×32 rebuild control](native-32-measurements.json) ·
[Reproduce native timings](models/README.md#native-cpu-timing)

### Order-one time method check

On the 2×2 mesh, native backward Euler matched an independent discrete
temperature and every parameter sensitivity at 0.25 and 0.5 s. There is
one free basis function on this mesh. Its mass is 1/9 and its stiffness is
8 times the mean conductivity divided by 3. The check integrates the
manufactured load against that basis, then advances the resulting scalar
equation by backward Euler. The largest native absolute difference was
1.21e-13 in the reported SI quantities.

We requested JIDA/KLU with `max_order=1` and the initial, minimum and
maximum steps all set to 1/32 s. Both models accepted the prescribed 16
steps with zero retries. The accepted-step trace used order 2 or 3 on six
steps for A and eleven for B. The maximum temperature differences from the
discrete backward-Euler solution were 8.40e-6 K and 4.06e-5 K. The
parameter derivatives also differed. A timing on this grid would still
compare different time methods.

We recovered each order from the BDF coefficient used in the step and checked
the step width against the elapsed time. The release trace header stores the
order proposed for the following step. [IDA coefficients](https://github.com/stmorgenstern/diff-soup/blob/5aad1de42edf269de0c784c2071e2e2b1456606d/diff_soup/timestepping/vsvo/engines/ida/coeffs.py#L144-L154) · [Trace writer](https://github.com/stmorgenstern/diff-soup/blob/5aad1de42edf269de0c784c2071e2e2b1456606d/diff_soup/timestepping/vsvo/common/_driver_loop.py#L1187-L1195)

The release's accepted-step update calls the order selector without passing
the requested maximum. [Call site](https://github.com/stmorgenstern/diff-soup/blob/5aad1de42edf269de0c784c2071e2e2b1456606d/diff_soup/timestepping/vsvo/engines/ida/step.py#L954-L964) · [Selector default](https://github.com/stmorgenstern/diff-soup/blob/5aad1de42edf269de0c784c2071e2e2b1456606d/diff_soup/timestepping/vsvo/engines/ida/complete_step.py#L144-L155)

In an isolated CPU copy we passed the configured order limit to that selector
and repeated the same runs. All 16 steps then used order one for each model.
The temperature and every parameter derivative agreed with discrete backward
Euler within 5.69e-14 in the reported SI quantities. All timing results in
this experiment use the published release. The measurement file includes the
source hashes, exact edit and traces for this control.

![Actual JIDA orders reach three for both models despite a requested upper bound of one.](jida-order-one-trace.png)

Run `python check_time_method.py A` and `python check_time_method.py B`
in the CPU environment above. Each command prints a JSON report and
exits with status 1 when the methods fail to match. The report includes
the accepted times and orders, the discrete references and errors for each
quantity. [Measurements](jida-order-one-measurements.json)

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

Model A uses 108 lines for the residual adapter and 67 for the solver
wrapper, including comments and blank lines. Model B adds zero lines to
either file. Both models use the public
`ImplicitProblem`, `DAEStructure`, `ResidualLinearization`,
`ResidualSparsity`, `linear.SparseTopology`, `JIDA.stock`, `SaveAt`
and `pdesolve`. The reverse-mode checks use `CheckpointAdjoint()`. The
checks read `Solution.ys`, `ts`, `ok` and `valid_count`. The time-method
check also reads the public trace header, IDA coefficients `alphas` and
`cj`, and step counts in `Solution.stats`. These fields and the call
signatures used here are present in both [1.1.0](https://pypi.org/project/diff-soup/1.1.0/)
and [1.2.0](https://pypi.org/project/diff-soup/1.2.0/).
The release comparison covers the Python source. The numerical results
above use 1.2.0. In that version the forward JVP differentiates the
trajectory with the realized step sizes and orders held fixed, including
the [initial step](https://github.com/stmorgenstern/diff-soup/blob/bca6ae8/diff_soup/timestepping/vsvo/engines/ida/step.py#L653),
[accepted steps](https://github.com/stmorgenstern/diff-soup/blob/bca6ae8/diff_soup/timestepping/vsvo/engines/ida/complete_step.py#L258)
and [retries](https://github.com/stmorgenstern/diff-soup/blob/bca6ae8/diff_soup/timestepping/vsvo/engines/ida/failure.py#L285).
