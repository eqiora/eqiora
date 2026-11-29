//! A manufactured uniform heat field exercises the ordinary threaded solve and its sensitivity.
use super::*;
use eqiora_backend_rayon::{CpuThreadPool, RAYON_EXECUTION_PROVIDER};

fn model(
    geometry: &CanonicalGeometryV1,
    domain: &str,
    storage: bool,
    boundary: &str,
) -> ModelEnvelope {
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
    let body = geometry.entity_set("region").unwrap();
    let supports = ["body", "left", "right", "bottom", "top"].map(|n| {
        if n == "body" {
            (n, body, None)
        } else {
            (n, geometry.entity_set(n).unwrap(), Some(("body", body)))
        }
    });
    compile_model(
        "threaded-heat.eqi",
        &source,
        geometry,
        "Heat",
        &supports,
        &[(
            "heating",
            DynQuantity::new(
                1.,
                DimExponents::from_integers([0, 0, -1, 0, 0, 0, 0]).unwrap(),
            ),
        )],
    )
}

fn resolve(
    model: &ModelEnvelope,
    geometry: &CanonicalGeometryV1,
    workers: Option<NonZeroUsize>,
    temporal: bool,
    backend: &dyn LinearSolverBackend,
) -> Result<ResolvedCommonPlan, Diagnostic> {
    let mut linear = exact_reference_linear(
        LinearSolver::BiConjugateGradientStabilized,
        1e-11,
        1e-13,
        NonZeroUsize::new(1000).unwrap(),
    );
    if let Some(workers) = workers {
        linear = linear.with_execution(RAYON_EXECUTION_PROVIDER, workers);
    }
    ResolvedCommonPlan::resolve(
        model,
        cartesian_rectangle_resources(geometry, [4, 4]),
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
    let geometry = rectangle();
    let model = model(&geometry, "1", true, "heating*time()");
    let workers = NonZeroUsize::new(2).unwrap();
    let pool = CpuThreadPool::new(workers).unwrap();
    let backend = pool
        .solver(
            Target::HostCpu { threads: workers },
            &REFERENCE_LINEAR_SOLVER,
        )
        .unwrap();
    let resolved = resolve(&model, &geometry, Some(workers), true, &backend).unwrap();
    assert!(resolve(&model, &geometry, NonZeroUsize::new(3), true, &backend).is_err());
    let bytes = resolved.to_bytes().unwrap();
    let replay = ResolvedCommonPlan::decode_for_replay(&bytes).unwrap();
    assert!(
        replay
            .linear_execution(&[SERIAL_EXECUTION_PROVIDER])
            .is_err()
    );
    assert_eq!(
        replay
            .linear_execution(&[RAYON_EXECUTION_PROVIDER])
            .unwrap(),
        Some((RAYON_EXECUTION_PROVIDER, workers))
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
    let replayed = replay.resolve(&backend, &[]).unwrap();
    assert_eq!(replayed, resolved);
    let plan = replayed.as_spatial().unwrap();
    let initial = plan.initial_state(Some(0.), Vec::new()).unwrap();
    let step = plan.advance_scalar(&initial, &backend).unwrap();
    let execution = step.execution.as_ref().unwrap();
    let crate::common_result::evidence::CommonSolveHistory::Linear(solve) = &execution.solve else {
        panic!("expected a linear heat step");
    };
    for evidence in [solve.execution(), solve.verification()] {
        assert_eq!(evidence.adapter(), RAYON_EXECUTION_PROVIDER.id().as_str());
        assert_eq!(
            evidence.topology(),
            crate::CommonExecutionTopology::Host { workers: 2 }
        );
    }
    // The uniform heating raises every physical coefficient by 0.125 m.
    for (u, expected) in step
        .state()
        .spatial_values()
        .unwrap()
        .iter()
        .zip(initial.spatial_values().unwrap())
    {
        assert!((u - expected - 0.125).abs() < 1e-9);
    }

    let request =
        CommonTransientRunRequest::from_steps(replayed.clone(), initial, 1, vec![1]).unwrap();
    let trajectory =
        crate::CommonTrajectory::accept_spatial_transient(request.clone(), vec![(1, step)])
            .unwrap();
    let artifact = trajectory.to_bytes().unwrap();
    assert_eq!(
        crate::CommonTrajectory::from_bytes(&artifact, &replayed).unwrap(),
        trajectory
    );
    let parameter = plan
        .admission
        .program()
        .nodes()
        .find_map(|node| match node {
            eqiora_schema::kernel::KernelNode::Parameter(p) => Some(p.id()),
            _ => None,
        })
        .unwrap();
    let field = plan.fields().next().unwrap().0.erase();
    let point = plan
        .differentiate_step(
            &request,
            &[parameter],
            None,
            &[field],
            &Default::default(),
            &backend,
        )
        .unwrap();
    let tangent = point.linearization();
    let relation = tangent.relation();
    let accepted =
        eqiora_differentiation::AcceptedLinearization::new_with_canonical_state_jacobian(
            relation,
            relation.state_jacobian(),
            tangent.state_scalar_domain(),
            tangent.acceptance(),
        )
        .unwrap();
    let jvp = eqiora_differentiation::forward_sensitivity(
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
            eqiora_solver::ExecutionReport::host(RAYON_EXECUTION_PROVIDER.id(), workers)
        );
    }
}

#[test]
fn threaded_run_replay_keeps_workers_and_excludes_steady_and_complex_plans() {
    let geometry = rectangle();
    let workers = NonZeroUsize::new(2).unwrap();
    let pool = CpuThreadPool::new(workers).unwrap();
    let backend = pool
        .solver(
            Target::HostCpu { threads: workers },
            &REFERENCE_LINEAR_SOLVER,
        )
        .unwrap();
    for (domain, transient) in [("1", false), ("complex<1>", true)] {
        let model = model(&geometry, domain, transient, "0");
        resolve(&model, &geometry, None, transient, &REFERENCE_LINEAR_SOLVER).unwrap();
        let diagnostic =
            resolve(&model, &geometry, Some(workers), transient, &backend).unwrap_err();
        assert!(
            diagnostic.message().contains("placement is unsupported"),
            "{diagnostic}"
        );
    }
    let autonomous = model(&geometry, "1", true, "0");
    let plan = resolve(&autonomous, &geometry, Some(workers), true, &backend).unwrap();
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
