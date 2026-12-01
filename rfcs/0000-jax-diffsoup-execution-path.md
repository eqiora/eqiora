# RFC 0000: JAX and diff-soup execution path

- Status: Draft
- Authors: Eqiora contributors
- Created: 2026-11-25
- Related RFCs and evidence: [RFC 0010](0010-execution-backend-contracts.md),
  [RFC 0011](0011-implicit-differentiation-contracts.md),
  [RFC 0012](0012-python-interop-boundaries.md),
  [RFC 0019](0019-device-execution-contracts.md),
  [RFC 0020](0020-local-action-kernel-boundary.md),
  [RFC 0062](0062-cuda-fixed-mesh-fsi.md), [RFC 0063](0063-mpi-cuda-fixed-mesh-fsi.md);
  [diff-soup](https://github.com/stmorgenstern/diff-soup) at `bca6ae8`

## Summary

Eqiora keeps model meaning and discretization in Rust and adds a second,
explicitly chosen execution path: a fixed Python adapter turns the discretized
model into JAX operations and solves it with diff-soup on CPU or an NVIDIA GPU.
This RFC stays Draft until one heat-conduction experiment meets the criteria
below, and it does not stop or delete any existing backend.

## Motivation

Users want to write a model once, solve it fast on a GPU, and differentiate the
result. Today the GPU part of that is thin. The
[execution capability rows](../docs/capabilities/11-cpu-distributed-accelerator-and-cloud-execution.md)
show CUDA sparse action and Jacobi-CG / identity-MINRES on one device, while GPU
assembly, direct solvers, stronger preconditioners, multi-GPU and kernel fusion
are open. Parameter derivatives exist on CPU only
([differentiation rows](../docs/capabilities/10-differentiation-optimization-uncertainty-and-data.md)).
GPU differentiation and adaptive time integration with derivatives do not
exist.

Closing those gaps in Rust alone means building and maintaining what the JAX
ecosystem already provides: device code generation, automatic differentiation,
batching and a sparse direct solver binding. The CubeCL experiment
([RFC 0020](0020-local-action-kernel-boundary.md)) did not graduate because
`f64` was missing from its shared CUDA/HIP type set.

diff-soup (BSD-3-Clause, Python/JAX with C++/CUDA) already connects sparse
Jacobians from automatic differentiation with graph colouring, adaptive
variable-order implicit integrators (BDF, NDF, IDA for index-1 DAEs),
factorization reuse, cuDSS sparse direct solves on GPU, KLU on CPU, and
gradients through the solve. Its public `ImplicitProblem` and `MassProblem`
accept a residual function and declared Jacobian sparsity, so a caller can
bring its own discretization instead of using diff-soup's Recipe API.

Eqiora's distinct value is upstream of the solver: checked units and types,
explicit choice and combination of discretizations, conserving connections,
moving-mesh and coupling work, and the link between model, run and result.
This RFC keeps that value and borrows a mature solver stack for GPU work.

## Proposed design

### Stages

| Stage | What happens | Needs |
| --- | --- | --- |
| 0. Experiment | One heat model under `experiments/`, marked exploratory. No public API, no capability rows. | Nothing; allowed while this RFC is Draft |
| 1. Limited capability | Transient scalar diffusion on 2D Cartesian Q1 or TPFA meshes through a public backend choice and Python extras. | Stage 0 passes; this RFC is accepted |
| 2. Wider coverage | Nonlinear terms, DAEs and further model classes, one verified case at a time. | A registered case per capability row |

Retiring or freezing the CUDA backends and replacing MPI plus GPU are not part
of this RFC (see [existing backends](#existing-backends)).

### One meaning, two execution paths

```text
Eqiora source → parse → units and types → resolve → discretize (Rust)
                                                    │
                       ┌────────────────────────────┴───────────────────────────┐
                       ▼                                                        ▼
        Native Rust path (default on CPU)                  JAX path (chosen explicitly)
        CPU threads, MPI; no Python needed                 fixed adapter → JAX ops → diff-soup
        CLI, Studio, language server, embedding            CPU or NVIDIA GPU; grad, vmap, fitting
```

- Rust owns every step up to and including discretization. The JAX path adds no
  physics, operator meaning, boundary condition or unit handling.
- The native path is the default for CPU runs and the only path the CLI, Studio
  and language server need. It keeps Python-free installs and MPI.
- The JAX path is selected explicitly by the run's backend choice. It serves
  gradients through the solve, batched runs, parameter estimation and GPU
  speed. It also runs on CPU so that it can be tested without a GPU and used
  by people who have no GPU.
- A GPU request that names no backend returns a diagnostic listing the
  choices. It does not pick the JAX path on its own, because that would also
  change the time method (see [time method](#time-method)).

Both paths are reached through the same compile → resolve → run core, so this
is one model with two backends, not two clients with private semantics.

### What the adapter receives

A fixed Python module in `eqiora-python` receives the discretized model as
data and builds JAX operations from it. Rust never writes per-model Python
source. The data is passed in memory through PyO3 as plain arrays and tables.
It is not written to disk and is not a persisted schema.

The data comes from the resolved spatial plan that already drives native runs
and native parameter derivatives
([`CommonSpatialPlan`](../crates/eqiora-numerics/src/numerical_admission.rs)),
so both paths read coefficient expressions and parameter bindings from one
place. It does not come from
[`LocalLinearActionIr`](../crates/eqiora-ir/src/local_action.rs). That type
stores numbers that were already evaluated, so the derivative from a model
parameter to the matrix entries is lost before JAX sees anything.

The adapter input has three parts:

1. **Fixed tables** (numbers): per-entity basis, geometry and quadrature
   factors, gather/scatter maps, the DOF layout, constrained DOFs and the
   Jacobian sparsity.
2. **Expressions** (graphs, not numbers): every term whose value depends on a
   Parameter, on time or on the State. This covers coefficients, sources,
   boundary values and mass terms. Parameters, time and the State appear as
   named inputs, so nonlinear terms need no second format.
3. **Parameter table**: name, unit, shape and current value of each Parameter.

In Stage 0, Rust exports mass, diffusion and source contributions in one term
format. Each term supplies a weighted local table, a coefficient expression
and an input (local time derivative, local state or the constant one). The
adapter evaluates the expression at the quadrature points, contracts the
table with those values and the input, and scatters the result to the
residual. All three terms use the same contraction.

Rust still chooses the discretization: where each expression is evaluated
(quadrature points, cell centres, faces) and how the result combines with the
fixed tables. Only the evaluation of the expressions is left to JAX.

The adapter is a second evaluator of Eqiora expressions, so its meaning must
not drift from the Rust one:

- The expression operations form a closed list owned by Rust and versioned
  with the adapter input.
- The list holds pointwise scalar operations only. Rust resolves spatial
  operations (pullbacks, coordinate-map factors, point evaluation) before
  export. A model where one of them depends on a Parameter returns a typed
  diagnostic for now.
- `Require` and `Select` are outside the first list. JAX evaluates both arms
  of a branch and cannot reject an input inside compiled code, so their Rust
  meaning would not carry over.
- Rust returns a typed diagnostic for an operation outside the list before
  any Python runs.
- The adapter maps each operation to one JAX operation and adds none of its
  own.
- Each operation has a test that compares the JAX result with the Rust
  evaluator on shared sample points.

From this input the adapter produces, for diff-soup:

- a residual `(t, y, ydot, theta, control) -> F`, or `rhs` plus a
  `MassOperator`;
- a `DAEStructure` marking differential and algebraic unknowns;
- a `ResidualLinearization` holding the declared sparsity of `dF/dy` and
  `dF/dydot`. Jacobian values come from JAX differentiation unless Rust
  supplies them.

The residual must be made of JAX operations that XLA can see. Calling the
existing Rust kernels through the CPU typed-FFI adapter does not meet this:
it cannot run on a GPU and hides the kernel from fusion.

### Time method

The time integrator and its tolerances are part of the user's method choice.
Today the two paths share no time method:

- Native spatial transient runs use fixed-step backward Euler, and
  derivatives also compose through implicit midpoint (see the
  [differentiation rows](../docs/capabilities/10-differentiation-optimization-uncertainty-and-data.md)).
- diff-soup at the pinned revision offers the variable-step, variable-order
  solvers `JNDF`, `JBDF` and `JIDA`, with options for step bounds and maximum order. Its
  [solver documentation](https://github.com/stmorgenstern/diff-soup/blob/bca6ae8/docs/overview/simulation/solvers.md)
  names no fixed-step method.

So:

- A run on the JAX path names one of that path's integrators and its
  tolerances. A method a path does not support returns a typed diagnostic.
  Neither path substitutes another integrator.
- Until a shared method exists, moving a model between the two paths changes
  the backend and the time method together. User documentation says so when
  Stage 1 ships.
- A shared method is not a condition for Stage 1. The residual check and the
  independent references in [differentiation](#differentiation) do not need
  one.
- Setting `max_order=1` and equal step bounds in JIDA 1.2.0 did not
  reproduce native backward Euler. Both CPU heat runs accepted all 16
  prescribed steps, but the trace showed orders 2 and 3. Native temperatures
  and sensitivities matched the independent discrete solution. Keep the time
  methods distinct and require evidence that a backend honors any order limit
  before exposing it. [Step traces and discrete checks](https://github.com/eqiora/eqiora/pull/1894)
- A variable-order method for the native path is a separate roadmap item,
  judged by its value to CPU and MPI users. This RFC does not ask diff-soup
  for a fixed-step integrator.

### Units

Rust checks dimensions before lowering and hands the adapter coherent-SI
arrays together with their unit metadata. The adapter does not strip, guess or
rescale units. Results return to the same unit-carrying Result types as the
native path.

### Differentiation

On the JAX path, gradients come from JAX and diff-soup through the solve. On
the native path they come from the existing Rust forward and adjoint
machinery.

diff-soup's reverse mode (`CheckpointAdjoint`) replays the step decisions that
the forward pass recorded
([sensitivities](https://github.com/stmorgenstern/diff-soup/blob/bca6ae8/docs/overview/simulation/sensitivities.md)).
Its gradient is therefore the derivative of the computed trajectory with the
accepted steps held fixed. The experiment records what forward mode does with
step-size control before any adaptive derivative is offered to users.

What is checked across the two paths:

1. **Residual agreement.** At the same `(t, y, ydot, theta)`, the JAX residual
   and its Parameter derivative agree with the Rust residual to rounding
   error. This tests the adapter alone and does not depend on the integrator.
   It is a consistency check, not a source of expected values.
2. **Independent references.** Each path's solution and gradient are compared
   with a reference that neither path produced. Solution and gradient have
   separately stated tolerances. A forward solver tolerance is not a gradient
   error bound.
3. **No trajectory equivalence claim.** Solutions or gradients are compared
   between paths only when both run the same fixed time discretization, with
   the same initial conditions, objective and output times. Without that, the
   documentation does not say the paths were tested against each other.

### Packaging

- diff-soup is an optional extra of the Python package, for example
  `eqiora[jax-solve]` for CPU and `eqiora[cuda12]` / `eqiora[cuda13]` for GPU.
  The base wheel does not depend on it and keeps its Python 3.11 floor.
- The existing `jax` extra pins `jax==0.11.0`. diff-soup requires
  `jax>=0.11.1,<0.12`. Importing the existing `eqiora.jax` bridge with
  the experiment's JAX 0.11.2 fails because `jax.experimental.hijax` no
  longer exports `VJPHiPrimitive`. Stage 1 must adapt the bridge to a
  shared JAX version and rerun typed-FFI verification in the same PR.
- The extra inherits diff-soup's limits: Linux on x86-64 or aarch64, Python
  3.12 or 3.13, and compute capability 8.0 or newer on GPU. On other
  platforms, choosing the JAX path returns a typed diagnostic that names the
  limit.
- Stage 1 checks that the extra installs next to the JAX that Colab ships.
- All four published diff-soup 1.2.0 wheels include KLU and BTF as shared
  libraries under LGPL-2.1-or-later. The AArch64 wheels bundle the GCC OpenMP
  runtime. The x86-64 wheels also bundle the GCC support and Fortran runtimes
  and LGPL-licensed quadmath. The wheels include the GCC Runtime Library
  Exception and the component licences. This inventory covers Python 3.12
  and 3.13. The packaging review for Stage 1 also covers its selected CUDA
  dependencies. The experiment uses neither upstream extra that installs
  gmsh (`mesh` and `dev`). [Release files](https://pypi.org/project/diff-soup/1.2.0/#files)
  · [Third-party notices](https://github.com/stmorgenstern/diff-soup/blob/5aad1de42edf269de0c784c2071e2e2b1456606d/THIRD_PARTY_NOTICES.md#suitesparse-klu-and-btf-lgpl-21-or-later-amd-colamd-and-suitesparse_config-bsd-3-clause)

### Existing backends

- **CPU typed-FFI JAX adapter: stays.** It lets JAX differentiate a native
  Rust solve. The JAX path runs the solve inside JAX. These are different
  uses. One public backend choice dispatches to each backend's own derivative
  implementation.
- **CUDA backends: unchanged by this RFC.** `eqiora-backend-cuda` and
  `eqiora-backend-mpi-cuda` keep their capabilities and may take fixes.
  Stopping or deleting them needs a separate RFC that shows, for each
  capability, either verified JAX-path coverage or a recorded decision to
  drop it. FSI and MPI plus CUDA have no JAX-path coverage.
- **New Rust work on GPU assembly, GPU direct solves and device-side
  differentiation waits for the Stage 0 result.** It is not cancelled.

### Not supported on the JAX path

Each of these returns a typed diagnostic, and the Stage 1 capability rows
record the gap.

- **Events and root registration.** diff-soup has events, but mapping Eqiora's
  event semantics onto them is separate work. It starts when a model needs it.
- **MPI domain decomposition.** It stays on the native path, and
  `eqiora-backend-mpi-cuda` remains the MPI plus GPU route. diff-soup documents
  MPI distribution of independent solves and multi-process cuDSS execution
  ([parallelism](https://github.com/stmorgenstern/diff-soup/blob/bca6ae8/docs/overview/inference/multi-gpu.md),
  [launcher](https://github.com/stmorgenstern/diff-soup/blob/bca6ae8/diff_soup/distributed/launch.py)).
  That divides work differently from Eqiora's partitions, and the mapping is
  untested. Spreading independent runs of a sweep or a fit over several GPUs
  does not touch Eqiora's partitions and is a Stage 2 candidate.
- **TPU and AMD GPUs.** cuDSS runs on NVIDIA only, and no sparse solver is
  chosen for other devices.

## Alternatives considered

1. **Grow the Rust-only GPU and differentiation stack** (CubeCL, Enzyme and
   similar). Keeps one language and Python-free GPU runs. Highest cost:
   Eqiora would maintain device code generation, AD and solver bindings
   itself, and CubeCL has already failed on `f64`.
2. **Rust discretization with Eqiora's own JAX execution.** Same split as this
   RFC, but Eqiora writes its own integrators, cuDSS binding and Jacobian
   colouring in JAX. This duplicates what diff-soup already ships. It is the
   fallback if diff-soup proves unsuitable: the adapter input and the JAX
   residual carry over unchanged.
3. **Translate Eqiora models into diff-soup's Recipe API.** Least adapter code,
   but diff-soup would discretize. CPU and GPU runs of the same model would
   then use different discretizations, and Eqiora would maintain a mapping
   from its operators to diff-soup's.
4. **Wrap Rust kernels through the existing typed-FFI adapter.** Reuses code,
   but runs on CPU only and is opaque to XLA.
5. **Port diff-soup to Rust.** No evidence that a rewrite alone improves
   numerical performance. Removing JAX would mean sourcing AD, batching and
   device execution separately. Targeted ports stay open: integrator ideas or
   sparsity reuse for the native CPU and MPI path, and measured bottlenecks.

## Compatibility and migration

- Stage 0 changes no source syntax, model semantics, public API or persisted
  schema.
- Stage 1 adds a public Python surface: the backend choice that selects the
  JAX path and the extras above. Python callers that do not opt in see no
  change.
- No existing backend, adapter or capability is removed.
- Capability rows in areas 10 and 11 gain entries for the JAX path as each
  piece is verified, starting in Stage 1.

## Verification

### Stage 0 experiment

The experiment lives in `experiments/jax-diffsoup-heat/`, marked exploratory
like the [CubeCL experiment](../experiments/cubecl-local-action/README.md). Its
README records workload sizes and the criteria below before the first run.

**Models.** Both are written in Eqiora source on a 2D Cartesian Q1 or TPFA
mesh.

- Model A: `TransientHeat2d` imported from the standard Scalar package, with
  constant conductivity as its one Parameter.
- Model B: the same law written by hand, because the standard component takes
  conductivity as a single Parameter. Here conductivity is an expression of
  position and two Parameters, and the source also depends on a Parameter.

**References.** Manufactured solutions that depend on the Parameters, so the
solution and its Parameter derivative both have closed forms. Synthetic data
for estimation is sampled from the closed form. No expected value comes from
Eqiora output.

**Steps.** Run in order and stop at the first failure.

1. CPU, residual only. Export the adapter input for Model A, build the JAX
   residual, and compare the residual and its Parameter derivative with the
   Rust residual at sample points.
2. CPU, solve. Run `ds.pdesolve` through `ImplicitProblem` or `MassProblem`.
   Compare the solution and the gradient with respect to conductivity against
   the reference while refining the mesh and tightening the time tolerance.
   The order-1 consistency check is recorded under
   [time method](#time-method).
3. Repeat the CPU residual, solution and gradient checks for Model B with
   the adapter from Model A. Inspect both exports and the adapter source.
   Record whether every term uses the shared format and contraction described
   in [What the adapter receives](#what-the-adapter-receives).
4. Estimation. Recover the Parameters of both models from synthetic data.
5. One NVIDIA GPU. Repeat steps 2 to 4 and record first-call time,
   steady-state time, transfer-inclusive time and peak host and device memory.

**The proposal is falsified if:**

- any Stage 0 term needs a second format or a separate Python assembly path,
  even if both paths were present for Model A;
- the residual needs per-model generated code, a model-specific Python
  formula or branch, or any adapter source change to run Model B;
- Parameter dependence cannot be exported from the resolved plan without a
  second, parallel lowering of the model in Rust;
- reaching diff-soup requires a module or name that starts with an
  underscore;
- the solution or the gradient does not converge to the reference at the
  order expected of the chosen discretization.

**Adoption criteria.** A correct adapter can still fail the motivation.

- GPU speed: at the largest mesh that fits the device, and at matched error
  against the reference, steady-state solve-plus-gradient time on the JAX
  path is lower than the native path on CPU threads of the same host. If it
  is not, GPU speed is not a reason to accept, and the RFC must stand on
  gradients and batching alone.
- Compile cost: first-call time is reported as the number of repeated solves
  needed to break even with the native path. That number is smaller than the
  number of solves in the estimation workload of step 4.
- Upkeep: record the adapter's line count for Model A and the lines added
  for Model B. Adding a model that uses the supported terms and expression
  operations must add zero adapter lines. Also record the diff-soup public
  names used and their changes between its last two releases.

**What passing shows.** It supports Stage 1 only. It does not show coverage
of FSI, events or distributed execution.

**Experiment outcome (2026-12-01).** Both Q1 heat models passed the CPU
and single-GPU temperature, forward sensitivity and parameter-recovery
checks. On CPU, checkpointed reverse-mode sensitivities for both fit
observations converged at second order for A and B. Batching distinct
parameter points also passed on CPU. Model B added zero adapter lines.
The maintainer chose to test native CPU threading before Stage 1.

At 128×128, a warm solve with all parameter gradients took 165.1 s for A
and 284.1 s for B with eight native workers on the same Xeon. One native
worker took 150.8 s and 260.2 s and was faster on every measured grid
from 16×16 through 128×128. Assembly and independent acceptance checks
remained serial. JAX on CPU with KLU took 7.04 s and 15.93 s at 128×128.
JAX on the RTX 6000 Ada with cuDSS took
0.123 s and 0.281 s including copies to the host. Every path met the same
analytic field and sensitivity error limits at both output times. Native
used fixed-step backward Euler and JAX used adaptive JIDA. In a separate
16×16 native control, switching from BiCGSTAB to sparse LU under the
same time integrator gave warm times of 2.115 to 2.441 s for A and 3.663
to 3.669 s for B. These comparisons do not isolate language overhead.

GPU startup paid back within both 16×16 fits. Counting from setup of
that mesh with persistent compilation caching disabled, GPU cumulative time
first fell below eight native workers on evaluation 5 of 11 for A and
1 of 3 for B. Native needed 64 steps for B to pass parameter refinement.
Across the whole 4×4, 8×8 and 16×16 process, CPU/KLU finished fastest for
both models. Workload size changes the backend choice.

At 512×512 both models passed on GPU, taking 1.48 s and 3.31 s per warm
full-field evaluation. Native A met the same error limits in 3,688.2 s per
warm evaluation with eight workers and a 1,000-iteration limit. The
eight-worker native B measurement with a 2,000-iteration limit is in
progress.
The next doubling hit Eqiora's Cartesian mesh
decoder limit before a GPU solve began. The square grid at 1024×1024
requires 1,050,625 vertices. A further doubling to 2048×2048 would also
exceed the mesher's separate in-memory budget. Its vertices, edges and
cells total 16,785,409 entities against a limit of eight million.
[Cartesian allocation checks](../crates/eqiora-meshing/src/cartesian_mesh.rs)

512×512 establishes a supported workload size. The card's capacity is
still unmeasured. Keep Stage 1 in draft while the speed criterion at the
device limit remains open. The
measurements support retaining the shared diff-soup adapter for this
experiment and give no performance basis for a full Rust port.
[Experiment, raw timings and analytic checks](https://github.com/eqiora/eqiora/pull/1894)

### Stage 1 and later

Each capability row is backed by a registered case under `verify/`, with
expected values from analytic, manufactured or published references or from
an established open-source tool.

## Security, safety, and governance

- New third-party native code enters through an optional Python extra:
  diff-soup, jaxlib and NVIDIA runtime wheels. Versions are pinned and
  reviewed. `deny.toml` covers Cargo only, so the Python dependency review is
  recorded in the PR that adds the extra.
- No change to CI trust paths in this RFC. GPU CI for the JAX path needs the
  trust review in [CI topology](../docs/development/ci-topology.md).
- diff-soup 1.2.0 declares no stability policy. Eqiora pins a version, uses
  public names only, and contributes fixes upstream rather than vendoring.

## Unresolved questions

These are deferred on purpose. None blocks Stage 0.

- Name of the CPU extra. `jax` is taken by the typed-FFI adapter;
  `jax-solve` is a placeholder until Stage 1.
- Saving the adapter input to disk. It becomes a schema and needs its own
  review. Decide when a user needs to run the JAX path without the Rust core
  in the same process.
- Branching expressions. `Require` and `Select` need a rule for domain checks
  inside compiled JAX code before they join the list.
- Default backend for a GPU request. Revisit the diagnostic once both paths
  share a time method.
