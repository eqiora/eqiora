//! A manufactured uniform heat field exercises the ordinary threaded solve and its sensitivity.
use eqiora::{
    Diagnostic,
    api::ModelDocument,
    artifact::{
        CartesianMeshCellsV2, GeometryMeshCorrespondenceEnvelopeV1,
        MeshProductionLineageEnvelopeV1, ModelEnvelope,
    },
    compiler::StaticBindingValue,
    geometry::GeometryGraph,
    realization::Target,
    solver::{
        LinearSolveRequest, LinearSolver, LinearSolverBackend, PreconditionerPolicy,
        REFERENCE_LINEAR_SOLVER, REFERENCE_SOLVER_PROVIDER, ReductionPolicy,
        SERIAL_EXECUTION_PROVIDER, SolverPlan,
    },
};
use eqiora_backend_rayon::{CpuThreadPool, RAYON_EXECUTION_PROVIDER};
use eqiora_numerics::{
    AuthenticatedCommonMesh, CommonExecutionTopology, CommonLinearRequest, CommonResult,
    CommonSolvePolicy, CommonSpatialPolicy, CommonTemporalPolicy, CommonTrajectory,
    CommonTransientRunRequest, ResolvedCommonPlan,
};
use std::{collections::BTreeMap, num::NonZeroUsize, ops::ControlFlow};

struct HeatFixture {
    model: ModelEnvelope,
    mesh: AuthenticatedCommonMesh,
    parameter: eqiora::Id<eqiora::kinds::Parameter>,
}

fn model(domain: &str, storage: bool, boundary: &str) -> HeatFixture {
    let factor = if domain == "complex<1>" {
        "math.complex(1,0)"
    } else {
        "1"
    };
    let initial = if storage {
        format!("initial {{u={factor}*0;}}")
    } else {
        String::new()
    };
    let storage = if storage { "storage u;" } else { "" };
    let source = format!(
        r#"
public component Heat(support body:volume(ambient_dimension=2),
    support left:boundary(parent=body), support right:boundary(parent=body),
    support bottom:boundary(parent=body), support top:boundary(parent=body),
    parameter heating:1/s) {{
    state u:{domain} on body in h1;
    {initial}
    law heat on body {{{storage} flux -1[m^2/s]*grad(u); source {factor}*heating;}}
    relation l on left {{trace(u)={factor}*({boundary});}}
    relation r on right {{trace(u)={factor}*({boundary});}}
    relation b on bottom {{trace(u)={factor}*({boundary});}}
    relation t on top {{trace(u)={factor}*({boundary});}}
}}"#
    );
    let graph = GeometryGraph::new();
    let square = graph.rectangle([0., 1.], [0., 1.]).unwrap();
    let edges = square.boundaries();
    let geometry = graph
        .build(
            &square,
            &BTreeMap::from([
                ("body".into(), vec![square.region().into()]),
                ("left".into(), vec![edges[0].into()]),
                ("right".into(), vec![edges[1].into()]),
                ("bottom".into(), vec![edges[2].into()]),
                ("top".into(), vec![edges[3].into()]),
            ]),
        )
        .unwrap();
    let body = geometry.entity_set("body").unwrap();
    let bindings = ["body", "left", "right", "bottom", "top"].map(|name| {
        (
            name,
            StaticBindingValue::GeometrySupport {
                geometry: &geometry,
                selection: geometry.entity_set(name).unwrap(),
                parent: (name != "body").then_some(body),
            },
        )
    });
    let mut bindings = bindings.to_vec();
    let dimension = eqiora::DimExponents::from_integers([0, 0, -1, 0, 0, 0, 0]).unwrap();
    let literal = eqiora::ValueLiteral::try_from(eqiora::DynQuantity::new(1., dimension)).unwrap();
    let heating = eqiora::language::SourceAstFactory::value_literal(
        &literal,
        None,
        eqiora::language::TextRange::default(),
        |_| None,
        |_| None,
        |_| None,
    )
    .unwrap();
    bindings.push(("heating", StaticBindingValue::Expression(&heating)));
    let document =
        ModelDocument::compile_selected("threaded-heat.eqi", &source, "Heat", &bindings).unwrap();
    let parameter = document
        .program()
        .nodes()
        .find_map(|node| match node {
            eqiora::kernel::KernelNode::Parameter(p) => Some(p.id()),
            _ => None,
        })
        .unwrap();
    let model = ModelEnvelope::from_program(document.program()).unwrap();
    let counts = [4, 4];
    let cells = CartesianMeshCellsV2::new(counts).unwrap();
    let (mesh, correspondence) =
        GeometryMeshCorrespondenceEnvelopeV1::from_planar_rectangle_v2_cartesian(&geometry, counts)
            .unwrap();
    let production = MeshProductionLineageEnvelopeV1::from_structured_cartesian_v2_resources(
        &cells,
        &geometry,
        &mesh,
        &correspondence,
    )
    .unwrap();
    let mesh =
        AuthenticatedCommonMesh::structured_cartesian(geometry, mesh, correspondence, production)
            .unwrap();
    HeatFixture {
        model,
        mesh,
        parameter,
    }
}

fn resolve(
    fixture: &HeatFixture,
    workers: Option<NonZeroUsize>,
    temporal: bool,
    backend: &dyn LinearSolverBackend,
) -> Result<ResolvedCommonPlan, Diagnostic> {
    let solver = SolverPlan::new(
        LinearSolver::BiConjugateGradientStabilized,
        1e-11,
        1e-13,
        NonZeroUsize::new(1000).unwrap(),
    )
    .unwrap()
    .with_preconditioner(PreconditionerPolicy::Identity)
    .with_reduction(ReductionPolicy::Reproducible);
    let mut linear = CommonLinearRequest::exact(solver, REFERENCE_SOLVER_PROVIDER).unwrap();
    if let Some(workers) = workers {
        linear = linear.with_execution(RAYON_EXECUTION_PROVIDER, workers);
    }
    ResolvedCommonPlan::resolve(
        &fixture.model,
        fixture.mesh.clone(),
        CommonSpatialPolicy::Q1,
        CommonSolvePolicy::Linear(linear),
        None,
        temporal.then(|| CommonTemporalPolicy::backward_euler(0.125).unwrap()),
        backend,
        None,
        None,
    )
}

#[test]
fn threaded_heat_steps_and_parameter_derivatives_use_the_selected_pool() {
    let model = model("1", true, "heating*time()");
    let workers = NonZeroUsize::new(2).unwrap();
    let pool = CpuThreadPool::new(workers).unwrap();
    let backend = pool
        .solver(
            Target::HostCpu { threads: workers },
            &REFERENCE_LINEAR_SOLVER,
        )
        .unwrap();
    let resolved = resolve(&model, Some(workers), true, &backend).unwrap();
    assert!(resolve(&model, NonZeroUsize::new(3), true, &backend).is_err());
    let bytes = resolved.to_bytes().unwrap();
    assert!(
        ResolvedCommonPlan::from_bytes_with_execution(
            &bytes,
            &[SERIAL_EXECUTION_PROVIDER],
            &[],
            |_| { panic!("the recorded Rayon provider is unavailable") }
        )
        .is_err()
    );
    assert!(ResolvedCommonPlan::from_bytes(&bytes, &REFERENCE_LINEAR_SOLVER, &[]).is_err());
    let wrong_pool = CpuThreadPool::new(NonZeroUsize::MIN).unwrap();
    let wrong_backend = wrong_pool
        .solver(
            Target::HostCpu {
                threads: NonZeroUsize::MIN,
            },
            &REFERENCE_LINEAR_SOLVER,
        )
        .unwrap();
    assert!(ResolvedCommonPlan::from_bytes(&bytes, &wrong_backend, &[]).is_err());
    let replayed = ResolvedCommonPlan::from_bytes_with_execution(
        &bytes,
        &[RAYON_EXECUTION_PROVIDER],
        &[],
        |request| {
            assert_eq!(request, Some((RAYON_EXECUTION_PROVIDER, workers)));
            Ok(std::sync::Arc::new(backend.clone()))
        },
    )
    .unwrap();
    assert_eq!(replayed, resolved);
    let plan = replayed.as_spatial().unwrap();
    let initial = plan.initial_state(Some(0.), Vec::new()).unwrap();
    let request =
        CommonTransientRunRequest::from_steps(replayed.clone(), initial, 1, vec![1]).unwrap();
    let ControlFlow::Continue(states) = request
        .advance_accepted_actions(&backend, |_, _| false)
        .unwrap()
    else {
        panic!("expected a complete run")
    };
    let (_, _, _, values) = plan
        .state_fields(states[0].1.state())
        .unwrap()
        .next()
        .unwrap();
    assert_eq!(values.len(), 25);
    assert!(values.iter().all(|u| (u - 0.125).abs() < 1e-9));
    let trajectory = CommonTrajectory::accept_spatial_transient(request.clone(), states).unwrap();
    let artifact = trajectory.to_bytes().unwrap();
    assert_eq!(
        CommonTrajectory::from_bytes(&artifact, &replayed).unwrap(),
        trajectory
    );
    let result = CommonResult::accept_trajectory(0., trajectory).unwrap();
    let solve = result.solve_evidence(Some(0), None).unwrap();
    for evidence in [solve.execution(), solve.verification()] {
        assert_eq!(evidence.adapter(), RAYON_EXECUTION_PROVIDER.id().as_str());
        assert_eq!(
            evidence.topology(),
            CommonExecutionTopology::Host {
                workers: workers.get()
            }
        );
    }
    let field = plan.fields().next().unwrap().0.erase();
    let point = plan
        .differentiate_step(
            &request,
            &[model.parameter],
            None,
            &[field],
            &Default::default(),
            &backend,
        )
        .unwrap();
    let tangent = point.linearization();
    let relation = tangent.relation();
    let accepted =
        eqiora::differentiation::AcceptedLinearization::new_with_canonical_state_jacobian(
            relation,
            relation.state_jacobian(),
            tangent.state_scalar_domain(),
            tangent.acceptance(),
        )
        .unwrap();
    let jvp = eqiora::differentiation::forward_sensitivity(
        &accepted,
        &[1.],
        replayed.operator_properties().unwrap(),
        LinearSolveRequest::new(&backend, plan.linear().clone()),
    )
    .unwrap();
    assert!(jvp.values().iter().all(|v| (v - 0.125).abs() < 1e-9));
    for report in [jvp.report().execution(), jvp.report().verification()] {
        assert_eq!(
            report,
            eqiora::solver::ExecutionReport::host(RAYON_EXECUTION_PROVIDER.id(), workers)
        );
    }
}

#[test]
fn threaded_run_replay_keeps_workers_and_excludes_steady_and_complex_plans() {
    let workers = NonZeroUsize::new(2).unwrap();
    let pool = CpuThreadPool::new(workers).unwrap();
    let backend = pool
        .solver(
            Target::HostCpu { threads: workers },
            &REFERENCE_LINEAR_SOLVER,
        )
        .unwrap();
    for (domain, transient) in [("1", false), ("complex<1>", true)] {
        let model = model(domain, transient, "0");
        resolve(&model, None, transient, &REFERENCE_LINEAR_SOLVER).unwrap();
        let diagnostic = resolve(&model, Some(workers), transient, &backend).unwrap_err();
        assert!(
            diagnostic.message().contains("placement is unsupported"),
            "{diagnostic}"
        );
    }
    let autonomous = model("1", true, "0");
    let plan = resolve(&autonomous, Some(workers), true, &backend).unwrap();
    let scheduled = plan.for_run(2, vec![2], &backend).unwrap();
    assert_eq!(
        scheduled.linear_execution_provider(),
        Some((RAYON_EXECUTION_PROVIDER, workers.get()))
    );
    assert!(plan.for_run(2, vec![2], &REFERENCE_LINEAR_SOLVER).is_err());
    assert_eq!(
        ResolvedCommonPlan::from_bytes(&scheduled.to_bytes().unwrap(), &backend, &[]).unwrap(),
        scheduled
    );
}
