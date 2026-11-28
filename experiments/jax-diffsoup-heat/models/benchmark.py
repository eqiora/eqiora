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
from native import resolve_model
from reference import temperature_and_gradient


def benchmark(case, cells, steps, repeats, max_errors):
    names = ("conductivity",) if case == "A" else ("conductivity", "slope")
    times = np.array([0.25, 0.5])
    start = perf_counter()
    model, plan = resolve_model(case, cells, step_s=times[-1] / steps)
    inputs = tuple(model.parameter(name) for name in names)
    values = tuple(parameter.value for parameter in inputs)
    field = model.field("definition.temperature")
    entities = plan.field_coefficient_entities(field)
    if any(dimension != 0 for dimension, _ in entities):
        raise ValueError("The experiment requires Q1 vertex coefficients")
    xy = plan.mesh.coordinates[[index for _, index in entities]]
    free = np.all((xy > 0) & (xy < 1), axis=1)
    xy = xy[free]
    state = eqiora.State.initial(plan)
    setup_s = perf_counter() - start

    temperature, gradients = temperature_and_gradient(case, *xy.T, times[:, None], values)
    reference = np.stack((temperature, *gradients))
    if max_errors is None:
        # Same analytic acceptance budget as the JAX refinement check.
        max_errors = [0.01 * abs(temperature - 300).max(), *(0.02 * abs(g).max() for g in gradients)]
    limits = np.asarray(max_errors)
    if limits.shape != (len(names) + 1,) or not np.all(np.isfinite(limits) & (limits > 0)):
        raise ValueError("Supply one positive finite error budget for temperature and each parameter")

    directions = np.eye(len(inputs))
    durations = []
    errors = np.zeros((len(names) + 1, len(times)))
    primal_adapters, jvp_adapters = set(), set()
    for _ in range(repeats + 1):
        start = perf_counter()
        # compile accepts and solves the default point. evaluate(default) alone reuses it.
        program = eqiora.diff.compile(
            plan, inputs=inputs, outputs=[field], state=state,
            steps=steps, output_steps=(steps // 2, steps),
        )
        results = [program.jvp(tuple(direction)) for direction in directions]
        observed = np.stack((results[0].output[0][:, free],
                             *(result.tangent[0][:, free] for result in results)))
        durations.append(perf_counter() - start)
        np.testing.assert_allclose(program.outputs[0].sample_times_s, times, rtol=0,
                                   atol=steps * np.finfo(float).eps)
        if observed.shape != reference.shape:
            raise ValueError("Native outputs do not cover the requested times and free vertices")
        errors = np.maximum(errors, abs(observed - reference).max(axis=2))
        for result in results:
            for step in result.evidence.steps:
                primal_adapters.update(solve.adapter for solve in step.primal_solves)
                jvp_adapters.add(step.derivative_solve.adapter)
        plan_identity = program.plan_identity
        del results, result, program
    if not np.isfinite(errors).all():
        raise ArithmeticError("Non-finite native temperature or parameter sensitivity")

    labels = ("temperature", *names)
    execution = plan.execution
    solve = plan.solve
    return {
        "case": case, "cells_per_axis": cells, "free_vertices": len(xy),
        "parameters": dict(zip(names, values, strict=True)), "times_s": times.tolist(),
        "max_abs_error_by_time": dict(zip(labels, errors.tolist(), strict=True)),
        "max_abs_error_limits": dict(zip(labels, limits.tolist(), strict=True)),
        "within_error_limits": bool((errors <= limits[:, None]).all()),
        "model_digest": model.digest, "plan_identity": plan_identity,
        "eqiora_version": eqiora.__version__, "host": platform.node(),
        "affinity_cpu_count": len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
        "execution_provider": execution.provider, "placement": execution.placement,
        "plan_workers": execution.workers, "primal_adapters": sorted(primal_adapters),
        "jvp_adapters": sorted(jvp_adapters), "precision": execution.scalar_type,
        "temporal": "backward_euler", "steps": steps, "step_s": plan.temporal.step_s,
        "solver": solve.algorithm, "solver_backend": solve.backend,
        "solver_version": solve.backend_version, "preconditioner": solve.preconditioner.kind,
        "reduction": solve.reduction, "rtol": solve.relative_tolerance,
        "atol": solve.absolute_tolerance, "max_iterations": solve.maximum_iterations,
        "setup_s": setup_s, "cold_s": durations[0], "warm_s": durations[1:],
        "warm_median_s": median(durations[1:]), "device_transfer_bytes": 0,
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
    args = parser.parse_args()
    if args.cells < 2 or args.steps < 2 or args.steps % 2 or args.repeats < 1:
        parser.error("need at least 2 cells per axis, positive even steps, and a warm repeat")
    report = benchmark(args.case, args.cells, args.steps, args.repeats, args.max_errors)
    print(json.dumps(report, allow_nan=False))
    if args.max_errors is not None and not report["within_error_limits"]:
        raise SystemExit(1)
