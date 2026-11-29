"""Fixed-step Q1 heat execution, replay and differentiation on a bounded CPU pool."""

import json

import eqiora as q
import numpy as np
import pytest

from test_heated_body_specimen import SPECIMEN, example


@pytest.fixture(scope="module")
def heat():
    geometry, bindings = example.geometry_and_bindings()
    model = q.compile(
        path=SPECIMEN / "handwritten.eqi", entry="TransientHeatedBody",
        geometry=geometry, bindings={**bindings, "capacity": 1.0},
    )
    mesh = q.meshing.generate(q.meshing.resolve(geometry, q.meshing.CartesianMesher(cells=(3, 3))))
    return model, mesh


def heat_plan(heat, **placement):
    model, mesh = heat
    solve = q.solve.Linear(
        algorithm=q.solve.LinearSolver.BiConjugateGradientStabilized,
        preconditioner=q.solve.Preconditioner.Identity, reduction=q.solve.Reduction.Reproducible,
        provider=q.solve.SolverProvider.reference(), relative_tolerance=1e-12,
        absolute_tolerance=1e-14, maximum_iterations=100, **placement,
    )
    return q.resolve(model, mesh=mesh, spatial=q.fem.Q1(), solve=solve,
                     temporal=q.time.BackwardEuler(1 / 24))


def check_report(report, adapter, workers):
    assert report.backend == "eqiora.reference"
    assert (report.adapter, report.workers) == (adapter, workers)
    assert (report.verification_adapter, report.verification_workers) == (adapter, workers)
    assert report.true_residual_norm <= report.residual_target


@pytest.mark.parametrize("placement,adapter,workers", [
    ({}, "eqiora.host.serial", 1), ({"workers": 2}, "eqiora.rayon", 2),
])
def test_q1_worker_placement_run_replay_and_parameter_products(heat, placement, adapter, workers):
    model, mesh = heat
    original = heat_plan(heat, **placement)
    schedule = dict(steps=2, output_steps=(1, 2))
    planned = q.Plan.from_bytes(original.to_bytes()).for_run(**schedule)
    plan = q.Plan.from_bytes(planned.to_bytes())
    assert plan.to_bytes() == planned.to_bytes()
    assert (plan.execution.provider, plan.execution.workers) == (adapter, workers)
    field = model.field("definition.temperature")
    state = q.State.initial(plan)

    # On this 3x3 mesh the four interior hats have equal temperatures. On the
    # reduced constant vector the Q1 mass and stiffness row sums are 25/324
    # and 5/3. Each unit source integrates to 1/9. At dt=1/24 the deficit
    # from the steady 1/15 K rise therefore shrinks by 10/19 each step.
    interior = np.all((mesh.coordinates > 0) & (mesh.coordinates < 1), axis=1)
    assert np.count_nonzero(interior) == 4
    response = (1 - (10 / 19) ** np.array([1, 2]))[:, None] / 15 * interior
    run = q.submit(plan, state=state, **schedule)
    result = run.result()
    assert run.adapter == result.adapter == adapter
    replayed = q.Result.from_bytes(plan, result.to_bytes())
    assert replayed.to_bytes() == result.to_bytes()
    assert replayed.adapter == adapter
    for i, accepted in enumerate(replayed.trajectory.states):
        np.testing.assert_allclose(accepted.field(field).values("vertex"), 300 + response[i],
                                   atol=1e-10, rtol=0)
        check_report(replayed.spatial_step(i).solve, adapter, workers)

    program = q.diff.compile(plan, inputs=(model.parameter("heating"),), outputs=(field,),
                             state=state, **schedule)
    point = program.evaluate((2.0,))
    del program, plan, planned, original, result, replayed, run
    np.testing.assert_allclose(point.primal().output[0], 300 + 2 * response, atol=1e-10, rtol=0)
    forward = point.jvp((1.0,))
    np.testing.assert_allclose(forward.tangent[0], response, atol=1e-10, rtol=0)
    reverse = point.vjp((np.ones_like(response),))
    np.testing.assert_allclose(reverse.input_cotangent, [response.sum()], atol=1e-10, rtol=0)
    for product in (forward, reverse):
        assert len(product.evidence.steps) == 2
        for step in product.evidence.steps:
            primal, = step.primal_solves
            check_report(primal, adapter, workers)
            check_report(step.derivative_solve, adapter, workers)


def test_heat_program_uses_edited_selected_and_unselected_parameters(heat):
    model, mesh = heat
    for name, value in (("heating", 3.0), ("capacity", 2.0)):
        model = model.commit(model.preview_value_edit(model.parameter(name).id, value))
    plan = q.Plan.from_bytes(heat_plan((model, mesh), workers=2).to_bytes())
    field = plan.model.field(model.field("definition.temperature").id)
    program = q.diff.compile(plan, inputs=(model.parameter("heating"),), outputs=(field,),
                             state=q.State.initial(plan), steps=2, output_steps=(1, 2))
    # Doubling capacity doubles the mass term. The backward-Euler decay factor
    # becomes (2*25/324)/(2*25/324 + (1/24)*(5/3)) = 20/29.
    interior = np.all((mesh.coordinates > 0) & (mesh.coordinates < 1), axis=1)
    response = (1 - (20 / 29) ** np.array([1, 2]))[:, None] / 15 * interior
    np.testing.assert_allclose(program.primal().output[0], 300 + 3 * response, atol=1e-10, rtol=0)
    varied = program.evaluate((1.5,)).jvp((1.0,))
    np.testing.assert_allclose(varied.output[0], 300 + 1.5 * response, atol=1e-10, rtol=0)
    np.testing.assert_allclose(varied.tangent[0], response, atol=1e-10, rtol=0)


def test_q1_worker_placement_rejects_foreign_execution_or_worker_count(heat):
    serial = heat_plan(heat)
    threaded = heat_plan(heat, workers=2)
    assert threaded.identity != serial.identity
    linear = json.loads(serial.to_bytes())["solve"]["linear"]
    for key in ("execution", "workers"):
        wire = json.loads(threaded.to_bytes())
        wire["solve"]["linear"][key] = linear[key]
        with pytest.raises(q.ValidationError):
            q.Plan.from_bytes(json.dumps(wire, separators=(",", ":")).encode())
    result = q.run(threaded, state=q.State.initial(threaded), steps=1, output_steps=(1,))
    with pytest.raises(q.ValidationError):
        q.Result.from_bytes(serial, result.to_bytes())


def test_q1_worker_request_rejects_zero_and_serial_only_solver(heat):
    with pytest.raises(TypeError, match="positive"):
        heat_plan(heat, workers=0)
    model, mesh = heat
    solve = q.solve.Linear(
        algorithm=q.solve.LinearSolver.SparseLu, provider=q.solve.SolverProvider.faer(),
        preconditioner=q.solve.Preconditioner.Identity, reduction=q.solve.Reduction.Fast,
        relative_tolerance=1e-12, absolute_tolerance=1e-14, maximum_iterations=100,
        workers=2,
    )
    with pytest.raises(q.ValidationError):
        q.resolve(model, mesh=mesh, spatial=q.fem.Q1(), solve=solve,
                  temporal=q.time.BackwardEuler(1 / 24))
