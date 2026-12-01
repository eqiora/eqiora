"""Create either experiment model through the public Eqiora frontend and Q1 solver."""
from pathlib import Path

import eqiora


DEFAULT_MAX_ITERATIONS = 1000


def material_defaults(case):
    """Material bindings used to generate the manufactured observations."""
    parameters = {"conductivity": 1.0}
    if case == "B":
        parameters["slope"] = 0.5
    return parameters


def resolve_model(
    case: str,
    cells: int,
    step_s: float,
    parameters: dict[str, float] | None = None,
    *,
    workers: int | None = None,
    solver: str = "bicgstab",
    max_iterations: int = DEFAULT_MAX_ITERATIONS,
):
    """Return the compiled model and fixed-step plan with the requested linear-solve workers."""
    if workers is not None and (type(workers) is not int or workers < 1):
        raise ValueError("workers must be a positive integer")
    path, entry = {"A": ("model_a.eqi", "HeatA"), "B": ("model_b.eqi", "HeatB")}[case]
    graph = eqiora.geometry.GeometryGraph()
    square = graph.rectangle(x_bounds=(0.0, 1.0), y_bounds=(0.0, 1.0))
    faces = ("left", "right", "bottom", "top")
    geometry = graph.build(square, named_topology={
        "body": square.region, **dict(zip(faces, square.boundaries, strict=True)),
    })
    body = geometry.selection("body")
    defaults = material_defaults(case)
    model = eqiora.compile(
        path=Path(__file__).with_name(path), entry=entry, geometry=geometry,
        bindings={**defaults, "body": body, **{f: (geometry.selection(f), body) for f in faces}},
    )
    for name, value in (parameters or {}).items():
        ref = model.parameter(name)
        model = model.commit(model.preview_value_edit(ref.id, value))
    mesh = eqiora.meshing.generate(eqiora.meshing.resolve(
        geometry, eqiora.meshing.CartesianMesher(cells=(cells, cells))))
    if solver == "bicgstab":
        algorithm = eqiora.solve.LinearSolver.BiConjugateGradientStabilized
        reduction = eqiora.solve.Reduction.Reproducible
        provider = eqiora.solve.SolverProvider.reference()
    elif solver == "sparse-lu":
        algorithm = eqiora.solve.LinearSolver.SparseLu
        reduction = eqiora.solve.Reduction.Fast
        provider = eqiora.solve.SolverProvider.faer()
    else:
        raise ValueError(f"unknown native heat solver {solver!r}")
    linear = eqiora.solve.Linear(
        algorithm=algorithm, reduction=reduction, provider=provider,
        preconditioner=eqiora.solve.Preconditioner.Identity,
        relative_tolerance=1e-12, absolute_tolerance=1e-14, maximum_iterations=max_iterations,
        **({"workers": workers} if workers is not None else {}),
    )
    plan = eqiora.resolve(model, mesh=mesh, spatial=eqiora.fem.Q1(), solve=linear,
                          temporal=eqiora.time.BackwardEuler(step_s=step_s))
    return model, plan


def check_program_default(program, expected_parameters):
    """Verify the cached primal against the requested fit starting point."""
    import numpy as np

    cached = program.primal().output[0]
    explicit = program.evaluate(tuple(expected_parameters)).primal().output[0]
    np.testing.assert_array_equal(cached, explicit, err_msg="program default differs from model edit")
    return cached


def check_receipts(results, names, steps, provider, workers):
    """Check the producer and verifier of every forward and derivative step."""
    summary = {}
    expected = (provider, workers)
    for name, result in zip(names, results, strict=True):
        evidence = result.evidence.steps
        if len(evidence) != steps:
            raise RuntimeError(f"{name} has {len(evidence)} step reports, expected {steps}")
        for i, step in enumerate(evidence, 1):
            forward, derivative = step.primal_solves, step.derivative_solve
            if len(forward) != 1 or derivative is None:
                raise RuntimeError(f"{name} step {i} needs one forward and one derivative report")
            for role, receipt in (("forward", forward[0]), (name, derivative)):
                actual = (receipt.adapter, receipt.workers)
                verified = (receipt.verification_adapter, receipt.verification_workers)
                if actual != expected or verified != expected:
                    raise RuntimeError(
                        f"{role} step {i} expected {expected}, solved on {actual}, verified on {verified}"
                    )
                summary[role] = {
                    "adapter": actual[0], "workers": actual[1],
                    "verification_adapter": verified[0], "verification_workers": verified[1],
                }
    return summary


def reference_errors(case, cells, parameters):
    """Compare the native final field and JVPs with the continuum solution at 0.25 s."""
    import numpy as np
    from reference import temperature_and_gradient

    names = ("conductivity",) if case == "A" else ("conductivity", "slope")
    model, plan = resolve_model(case, cells, step_s=0.25 / cells, parameters=parameters)
    program = eqiora.diff.compile(
        plan, inputs=[model.parameter(name) for name in names],
        outputs=[model.field("definition.temperature")], state=eqiora.State.initial(plan),
        steps=cells, output_steps=(cells,),
    )
    values = tuple(parameters[name] for name in names)
    evaluation = program.evaluate(values)
    x, y = plan.mesh.coordinates.T
    temperature, gradients = temperature_and_gradient(case, x, y, 0.25, values)
    errors = {"temperature": np.max(np.abs(evaluation.primal().output[0][-1] - temperature))}
    for name, direction, expected in zip(names, np.eye(len(names)), gradients, strict=True):
        tangent = evaluation.jvp(tuple(direction)).tangent[0][-1]
        errors[name] = np.max(np.abs(tangent - expected))
    return errors


if __name__ == "__main__":
    for case, parameters in (
        ("A", {"conductivity": 1.25}),
        ("B", {"conductivity": 1.25, "slope": 0.25}),
    ):
        previous = None
        for cells in (2, 4, 8):
            errors = reference_errors(case, cells, parameters)
            print(case, cells, "max errors", errors)
            if previous and not all(errors[k] < previous[k] for k in errors):
                raise ValueError(f"Native {case} failed its field or sensitivity refinement check")
            previous = errors
