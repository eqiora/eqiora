"""Compare a requested order-one JIDA trajectory with discrete backward Euler."""
import argparse
import json
from importlib.metadata import version

import eqiora
import jax
import numpy as np

from check_solution import solution_observation
from models.native import resolve_model

STEPS = 16
STEP_S = 1 / 32


def backward_euler_center(parameters):
    # On a 2x2 mesh the sole free Q1 basis is N=g(x)g(y), g(x)=2 min(x,1-x).
    # Integrating N² gives mass 1/9. Integrating k|grad N|² gives 8*mean(k)/3.
    a = parameters[0]
    b = parameters[1] if len(parameters) == 2 else 0
    mean_k = a + b / 2
    mass = 1 / 9
    rise = 0
    samples = []
    for i in range(1, STEPS + 1):
        t = i * STEP_S
        amplitude = t * (a + b * t)
        # Integral of N*x(1-x)*y(1-y) is (5/48)²; the odd part in x
        # of the remaining source vanishes on the symmetric square.
        load = (5 / 48) ** 2 * (a + 2 * b * t) + (5 / 24) * mean_k * amplitude
        rise = (mass * rise + STEP_S * load) / (mass + STEP_S * (8 / 3) * mean_k)
        if i in (STEPS // 2, STEPS):
            samples.append(300 + rise)
    return np.asarray(samples)


def native_fields(case, theta, times):
    model, plan = resolve_model(case, 2, step_s=STEP_S)
    names = ("conductivity",) if case == "A" else ("conductivity", "slope")
    inputs = tuple(model.parameter(name) for name in names)
    np.testing.assert_array_equal([p.value for p in inputs], theta)
    field = model.field("definition.temperature")
    xy = plan.mesh.coordinates[[i for _, i in plan.field_coefficient_entities(field)]]
    center = np.flatnonzero((xy == 0.5).all(axis=1)).item()
    program = eqiora.diff.compile(plan, inputs=inputs, outputs=[field], state=eqiora.State.initial(plan),
                                  steps=STEPS, output_steps=(STEPS // 2, STEPS))
    np.testing.assert_array_equal(program.outputs[0].sample_times_s, times)
    return np.stack([program.primal().output[0][:, center],
                     *(program.jvp(tuple(d)).tangent[0][:, center] for d in np.eye(len(theta)))])


def accepted_step_trace(trace):
    # In release 1.2.0 header.k and header.h are proposals for the NEXT
    # attempt. IDA computes alpha_s = -sum(1/j for j=1..k) from the order it
    # actually used, and cj = -alpha_s/h from the corresponding step size.
    accepted = np.asarray(trace.header.accepted, dtype=bool)
    endpoints = np.asarray(trace.header.t)[accepted]
    widths = np.diff(endpoints, prepend=0.0)
    alpha_s = np.asarray(trace.alphas)[accepted]
    harmonic = -np.cumsum(1.0 / np.arange(1, 6))
    matches = np.isclose(alpha_s[:, None], harmonic, atol=8 * np.finfo(float).eps, rtol=0)
    if not np.all(matches.sum(axis=1) == 1):
        raise ValueError("IDA step coefficient does not identify a unique order from 1 to 5")
    np.testing.assert_allclose(np.asarray(trace.cj)[accepted] * widths, -alpha_s,
                               atol=16 * np.finfo(float).eps, rtol=0)
    return endpoints, widths, np.argmax(matches, axis=1) + 1, alpha_s


def compare(case):
    controls = dict(rtol=1e-12, atol=1e-3, dt0=STEP_S, hmin=STEP_S, hmax=STEP_S,
                    max_order=1, max_steps=2 * STEPS, trace=True)
    solution, theta, xy, times = solution_observation(case, 2, "klu", plan_step_s=STEP_S, **controls)
    np.testing.assert_array_equal(xy, [[0.5, 0.5]])
    sol = solution(theta)
    if not bool(sol.ok) or int(sol.valid_count) != len(times):
        raise RuntimeError("JIDA did not return the requested trajectory")
    np.testing.assert_array_equal(sol.ts, times)
    endpoints, step_sizes, orders, alpha_s = accepted_step_trace(sol.trace)
    header = sol.trace.header
    proposed = np.asarray(header.k)[np.asarray(header.accepted, dtype=bool)]
    accepts, rejects = int(sol.stats.accepts), int(sol.stats.rejects)
    if len(orders) != accepts or int(sol.stats.trial_steps) != accepts + rejects:
        raise RuntimeError("JIDA trace and solver statistics disagree")

    def center(p):
        s = solution(p)
        return s.ys[:, 0], s.ok

    direction = jax.jit(lambda p, d: jax.jvp(center, (p,), (d,), has_aux=True))
    tangents = []
    for d in np.eye(len(theta)):
        y, dy, ok = direction(theta, d)
        if not bool(ok):
            raise RuntimeError("JIDA failed while evaluating a parameter derivative")
        np.testing.assert_allclose(y, sol.ys[:, 0], rtol=0, atol=128 * np.spacing(300.0))
        tangents.append(dy)
    observed = np.stack([sol.ys[:, 0], *tangents])
    # Complex-step differentiation of this analytic scalar recurrence needs
    # no subtraction of close values and is independent of either AD path.
    reference = np.stack([backward_euler_center(theta), *(
        backward_euler_center(theta + 1e-20j * d).imag / 1e-20 for d in np.eye(len(theta))
    )])
    native_errors = np.abs(native_fields(case, theta, times) - reference)
    jida_errors = np.abs(observed - reference)
    if not np.isfinite([native_errors, jida_errors]).all():
        raise ArithmeticError("nonfinite temperature or parameter sensitivity")
    # Accumulate the native relative residual tolerance and roundoff on the
    # 300 K background for each step and each unit parameter direction in SI.
    budget = STEPS * 300 * (1e-12 + 128 * np.finfo(float).eps)
    quantities = ["temperature", "conductivity"] + (["slope"] if len(theta) == 2 else [])
    fixed_grid = (accepts == STEPS and rejects == 0 and np.all(step_sizes == STEP_S)
                  and np.array_equal(endpoints, STEP_S * np.arange(1, STEPS + 1)))
    return dict(case=case, cells_per_axis=2, parameters=theta.tolist(), quantities=quantities,
                output_times_s=times.tolist(),
                diff_soup=version("diff-soup"), jax=version("jax"), solver="JIDA/klu",
                device=jax.devices()[0].platform, requested=controls, accepts=accepts, rejects=rejects,
                accepted_orders=orders.tolist(), accepted_steps_s=step_sizes.tolist(),
                accepted_times_s=endpoints.tolist(), accepted_alpha_s=alpha_s.tolist(),
                proposed_next_orders=proposed.tolist(), independent_backward_euler=reference.tolist(),
                native_absolute_errors=native_errors.tolist(), jida_absolute_errors=jida_errors.tolist(),
                absolute_error_budget=budget, matched_grid=bool(fixed_grid),
                matched_method=bool(fixed_grid and np.all(orders == controls["max_order"])
                                    and (native_errors <= budget).all() and (jida_errors <= budget).all()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=("A", "B"))
    report = compare(parser.parse_args().case)
    print(json.dumps(report, allow_nan=False))
    raise SystemExit(0 if report["matched_method"] else 1)
