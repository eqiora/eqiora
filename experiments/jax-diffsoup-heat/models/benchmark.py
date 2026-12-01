"""Benchmark one native heat trajectory and its parameter JVPs in a fresh process."""

import argparse
import json
import os
import platform
import resource
import sys
from statistics import median
from time import perf_counter

import eqiora
import numpy as np
from native import (
    DEFAULT_MAX_ITERATIONS, check_program_default, check_receipts, material_defaults, resolve_model,
)
from reference import temperature_and_gradient


def benchmark(
    case, cells, steps, repeats, max_errors=None, *, workers=None, reuse_program=True,
    solver="bicgstab", max_iterations=DEFAULT_MAX_ITERATIONS,
):
    if case not in ("A", "B"):
        raise ValueError("case must be A or B")
    for label, value, minimum in (("cells", cells, 2), ("steps", steps, 2), ("repeats", repeats, 1)):
        if type(value) is not int or value < minimum:
            raise ValueError(f"{label} must be an integer of at least {minimum}")
    if steps % 2:
        raise ValueError("steps must be even to save both 0.25 s and 0.5 s")
    target = material_defaults(case)
    names, values = tuple(target), tuple(target.values())
    initial = {name: 0.7 * value for name, value in target.items()} if reuse_program else None
    times = np.array([0.25, 0.5])
    start = perf_counter()
    model, plan = resolve_model(
        case, cells, step_s=times[-1] / steps, parameters=initial, workers=workers, solver=solver,
        max_iterations=max_iterations,
    )
    execution = plan.execution
    requested_workers = 1 if workers is None else workers
    provider = "eqiora.rayon" if requested_workers > 1 else "eqiora.host.serial"
    expected_placement = "host-threaded" if requested_workers > 1 else "host-serial"
    if (execution.provider, execution.placement, execution.workers) != (
        provider, expected_placement, requested_workers
    ):
        raise RuntimeError(f"requested {provider} with {requested_workers} workers, got {execution}")
    inputs = tuple(model.parameter(name) for name in names)
    default_values = tuple(parameter.value for parameter in inputs)
    np.testing.assert_array_equal(default_values, tuple((initial or target).values()))
    field = model.field("definition.temperature")
    entities = plan.field_coefficient_entities(field)
    if any(dimension != 0 for dimension, _ in entities):
        raise ValueError("The experiment requires Q1 vertex coefficients")
    xy = plan.mesh.coordinates[[index for _, index in entities]]
    free = np.all((xy > 0) & (xy < 1), axis=1)
    xy = xy[free]
    state = eqiora.State.initial(plan)

    def compile_program():
        return eqiora.diff.compile(
            plan, inputs=inputs, outputs=[field], state=state,
            steps=steps, output_steps=(steps // 2, steps),
        )

    # Program construction solves its default point. Charge that work to setup
    # when one program is retained across later parameter evaluations.
    retained = compile_program() if reuse_program else None
    setup_s = perf_counter() - start

    temperature, gradients = temperature_and_gradient(case, *xy.T, times[:, None], values)
    reference = np.stack((temperature, *gradients))
    if max_errors is None:
        # Same analytic acceptance budget as the JAX refinement check.
        max_errors = [0.01 * abs(temperature - 300).max(), *(0.02 * abs(g).max() for g in gradients)]
    limits = np.asarray(max_errors, dtype=float)
    if limits.shape != (len(names) + 1,) or not np.all(np.isfinite(limits) & (limits > 0)):
        raise ValueError("Supply one positive finite error budget for temperature and each parameter")

    directions = np.eye(len(inputs))
    durations = []
    errors = np.zeros((len(names) + 1, len(times)))
    for _ in range(repeats + 1):
        start = perf_counter()
        if retained is None:
            program = compile_program()
            evaluation = program
        else:
            program = retained
            evaluation = program.evaluate(values)
        results = [evaluation.jvp(tuple(direction)) for direction in directions]
        observed = np.stack((results[0].output[0][:, free],
                             *(result.tangent[0][:, free] for result in results)))
        durations.append(perf_counter() - start)
        if reuse_program:
            np.testing.assert_array_equal(evaluation.point, values)
        np.testing.assert_allclose(program.outputs[0].sample_times_s, times, rtol=0,
                                   atol=steps * np.finfo(float).eps)
        if observed.shape != reference.shape:
            raise ValueError("Native outputs do not cover the requested times and free vertices")
        errors = np.maximum(errors, abs(observed - reference).max(axis=2))
        receipts = check_receipts(results, names, steps, provider, requested_workers)
        plan_identity = program.plan_identity
        del results, evaluation, program
    if not np.isfinite(errors).all():
        raise ArithmeticError("Non-finite native temperature or parameter sensitivity")

    default_temperature_change = None
    if retained is not None:
        default = check_program_default(retained, default_values)
        default_temperature_change = float(abs(default[:, free] - observed[0]).max())
        if not np.isfinite(default_temperature_change) or default_temperature_change == 0:
            raise ArithmeticError("timed temperatures coincide with the cached default trajectory")

    labels = ("temperature", *names)
    affinity = sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None
    solve = plan.solve
    return {
        "case": case, "cells_per_axis": cells, "free_vertices": len(xy),
        "parameters": dict(zip(names, values, strict=True)), "times_s": times.tolist(),
        "max_abs_error_by_time": dict(zip(labels, errors.tolist(), strict=True)),
        "max_abs_error_limits": dict(zip(labels, limits.tolist(), strict=True)),
        "within_error_limits": bool((errors <= limits[:, None]).all()),
        "model_digest": model.digest, "plan_identity": plan_identity,
        "max_temperature_change_from_cached_default_K": default_temperature_change,
        "program_reused": reuse_program, "program_defaults": dict(zip(names, default_values, strict=True)),
        "eqiora_version": eqiora.__version__, "host": platform.node(),
        "affinity_cpu_count": len(affinity) if affinity is not None else None, "allowed_host_cpus": affinity,
        "execution_provider": execution.provider, "placement": execution.placement,
        "requested_workers": workers, "plan_workers": execution.workers,
        "primal_adapters": [receipts["forward"]["adapter"]],
        "jvp_adapters": sorted({receipts[name]["adapter"] for name in names}),
        "linear_solve_receipts": receipts, "precision": execution.scalar_type,
        "temporal": "backward_euler", "steps": steps, "step_s": plan.temporal.step_s,
        "solver": solve.algorithm, "solver_backend": solve.backend,
        "solver_version": solve.backend_version, "preconditioner": solve.preconditioner.kind,
        "reduction": solve.reduction, "rtol": solve.relative_tolerance,
        "atol": solve.absolute_tolerance, "max_iterations": solve.maximum_iterations,
        "setup_s": setup_s, "cold_s": durations[0], "warm_s": durations[1:],
        "time_to_first_result_s": setup_s + durations[0], "warm_median_s": median(durations[1:]), "device_transfer_bytes": 0,
        "peak_host_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
                               * (1 if sys.platform == "darwin" else 1024),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=["A", "B"])
    parser.add_argument("--cells", type=int, required=True, help="cells per axis")
    parser.add_argument("--steps", type=int, required=True, help="even number of steps to 0.5 s")
    parser.add_argument("--repeats", type=int, default=3, help="warm calls after the first")
    parser.add_argument("--max-errors", type=float, nargs="+",
                        help="absolute budgets for temperature, conductivity, then slope (B)")
    parser.add_argument("--workers", type=int, help="number of workers for the native linear solves")
    parser.add_argument("--solver", choices=("bicgstab", "sparse-lu"), default="bicgstab",
                        help="reference BiCGSTAB or serial faer sparse LU")
    parser.add_argument("--max-iterations", type=int, default=DEFAULT_MAX_ITERATIONS,
                        help="maximum iterations per native linear solve")
    parser.add_argument("--recompile-each-call", dest="reuse_program", action="store_false",
                        help="measure the cost of building a new program at each evaluation")
    args = parser.parse_args()
    try:
        report = benchmark(args.case, args.cells, args.steps, args.repeats, args.max_errors,
                           workers=args.workers, reuse_program=args.reuse_program, solver=args.solver,
                           max_iterations=args.max_iterations)
    except ValueError as error:
        parser.error(str(error))
    print(json.dumps(report, allow_nan=False))
    if not report["within_error_limits"]:
        raise SystemExit(1)
