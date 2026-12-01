use crate::{DifferentiableProgram, ModelDocument};
use eqiora_artifact::ModelEnvelope;
use eqiora_backend_rayon::{CpuThreadPool, RAYON_EXECUTION, RAYON_EXECUTION_PROVIDER};
use eqiora_numerics::{
    CommonAlgebraicPlan, CommonExecutionTopology, CommonLinearRequest, CommonSolvePolicy,
    ResolvedCommonPlan,
};
use eqiora_realization::Target;
use eqiora_solver::{LinearSolver, REFERENCE_LINEAR_SOLVER, SolverPlan};
use std::{num::NonZeroUsize, sync::Arc};

#[test]
fn evaluation_keeps_threaded_backend_for_primal_tangent_and_adjoint() {
    let workers = NonZeroUsize::new(2).unwrap();
    let pool = CpuThreadPool::new(workers).unwrap();
    let solver = Arc::new(
        pool.solver(
            Target::HostCpu { threads: workers },
            &REFERENCE_LINEAR_SOLVER,
        )
        .unwrap(),
    );
    let weak = Arc::downgrade(&solver);
    drop(pool);

    let document = ModelDocument::compile(
        "owned.eqi",
        "model M(){parameter p:1=4; variable w:1; relation balance{w=p;} observable output:1=w+p;}",
    )
    .unwrap();
    let model = ModelEnvelope::from_program(document.program()).unwrap();
    let policy = SolverPlan::new(
        LinearSolver::BiConjugateGradientStabilized,
        1e-13,
        1e-15,
        NonZeroUsize::new(8).unwrap(),
    )
    .unwrap();
    let request = CommonLinearRequest::exact(policy, REFERENCE_LINEAR_SOLVER.provider())
        .unwrap()
        .with_execution(RAYON_EXECUTION_PROVIDER, workers);
    let plan = CommonAlgebraicPlan::resolve(
        &model,
        CommonSolvePolicy::Linear(request),
        None,
        &[],
        None,
        solver.as_ref(),
    )
    .unwrap();
    let program = DifferentiableProgram::compile_with_shared_backend(
        ResolvedCommonPlan::Algebraic(Box::new(plan)),
        &[document.parameter_ref("p").unwrap()],
        &[document.observable_ref("output").unwrap().erase()],
        Default::default(),
        None,
        solver,
    )
    .unwrap();
    assert!(program.validate_map_execution().is_err());
    let evaluation = program
        .evaluate(&program.point_from_coordinates(&[3.]).unwrap())
        .unwrap();
    drop(program);
    assert!(weak.upgrade().is_some());
    let tangent = evaluation
        .identity()
        .tangent_from_coordinates(&[1.])
        .unwrap();
    let cotangent = evaluation
        .identity()
        .cotangent_from_coordinates(&[1.])
        .unwrap();
    let primal = evaluation.primal();
    let jvp = evaluation.jvp(&tangent).unwrap();
    let vjp = evaluation.vjp(&cotangent).unwrap();
    // w = p gives output 2p and derivative 2 in either direction.
    assert_eq!(primal.output().coordinates(), &[6.]);
    assert_eq!(jvp.derivative().coordinates(), &[2.]);
    assert_eq!(vjp.derivative().coordinates(), &[2.]);
    for report in [
        primal.evidence().steps()[0].primal_solve(0).unwrap(),
        jvp.evidence().steps()[0].derivative_solve().unwrap(),
        vjp.evidence().steps()[0].derivative_solve().unwrap(),
    ] {
        assert_eq!(report.verification(), report.execution());
        assert_eq!(report.execution().adapter(), RAYON_EXECUTION.as_str());
        assert_eq!(
            report.execution().topology(),
            CommonExecutionTopology::Host {
                workers: workers.get()
            }
        );
    }
    drop(evaluation);
    assert!(weak.upgrade().is_none());
}
