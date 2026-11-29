//! Materialize the host execution recorded in the native request or Plan.
use std::num::NonZeroUsize;
use std::sync::Arc;

use eqiora::Diagnostic;
use eqiora::backends::faer::FAER_SOLVER_PROVIDER;
use eqiora::backends::rayon::{CpuThreadPool, RAYON_EXECUTION_PROVIDER};
use eqiora::diagnostic::codes;
use eqiora::realization::Target;
use eqiora::solver::{
    ExecutionProvider, LinearSolverBackend, REFERENCE_LINEAR_SOLVER, REFERENCE_SOLVER_PROVIDER,
    SERIAL_EXECUTION_PROVIDER, SolverProvider,
};
use eqiora_numerics::{CommonSolvePolicy, ResolvedCommonPlan};

fn invalid(message: impl Into<String>) -> Diagnostic {
    Diagnostic::error(codes::INVALID_REALIZATION, message)
}

pub(crate) fn execution_backend(
    provider: SolverProvider,
    execution: ExecutionProvider,
    workers: usize,
) -> Result<Arc<dyn LinearSolverBackend + Send + Sync>, Diagnostic> {
    if execution == SERIAL_EXECUTION_PROVIDER && workers == 1 {
        return crate::execution::serial_solver(provider);
    }
    if execution != RAYON_EXECUTION_PROVIDER || provider != REFERENCE_SOLVER_PROVIDER {
        return Err(invalid(
            "the requested solver and host execution provider are unavailable together",
        ));
    }
    let workers = NonZeroUsize::new(workers)
        .ok_or_else(|| invalid("a host pool needs at least one worker"))?;
    let available = std::thread::available_parallelism().map_err(|error| {
        invalid(format!(
            "cannot determine the available host parallelism: {error}"
        ))
    })?;
    if workers > available {
        return Err(invalid(format!(
            "requested {workers} host workers, but only {available} are available"
        )));
    }
    let pool = CpuThreadPool::new(workers)?;
    let solver = pool.solver(
        Target::HostCpu { threads: workers },
        &REFERENCE_LINEAR_SOLVER,
    )?;
    Ok(Arc::new(solver))
}

// The serial resolver considers both Faer and the built-in reference solver.
// Keep this candidate set for new requests, replanning and canonical replay.
fn resolution_backend(
    execution: ExecutionProvider,
    workers: usize,
) -> Result<Arc<dyn LinearSolverBackend + Send + Sync>, Diagnostic> {
    let provider = if execution == SERIAL_EXECUTION_PROVIDER {
        FAER_SOLVER_PROVIDER
    } else {
        REFERENCE_SOLVER_PROVIDER
    };
    execution_backend(provider, execution, workers)
}

pub(super) fn requested_backend(
    solve: &CommonSolvePolicy,
) -> Result<Arc<dyn LinearSolverBackend + Send + Sync>, Diagnostic> {
    let (CommonSolvePolicy::Linear(linear) | CommonSolvePolicy::Newton { linear, .. }) = solve;
    let (execution, workers) = linear.execution();
    resolution_backend(execution, workers.get())
}

pub(super) fn replan_backend(
    plan: &ResolvedCommonPlan,
) -> Result<Arc<dyn LinearSolverBackend + Send + Sync>, Diagnostic> {
    let (execution, workers) = plan
        .linear_execution_provider()
        .unwrap_or((SERIAL_EXECUTION_PROVIDER, 1));
    resolution_backend(execution, workers)
}

pub(crate) fn decode_plan(bytes: &[u8]) -> Result<ResolvedCommonPlan, Diagnostic> {
    let plan = ResolvedCommonPlan::from_bytes_with_execution(
        bytes,
        &[SERIAL_EXECUTION_PROVIDER, RAYON_EXECUTION_PROVIDER],
        super::AVAILABLE_TIME_BACKENDS,
        |requested| {
            let (execution, workers) =
                requested.unwrap_or((SERIAL_EXECUTION_PROVIDER, NonZeroUsize::MIN));
            resolution_backend(execution, workers.get())
                .map(|backend| backend as Arc<dyn LinearSolverBackend>)
        },
    )?;
    if plan.as_spatial().is_none()
        && plan
            .linear_execution_provider()
            .is_some_and(|(execution, _)| execution != SERIAL_EXECUTION_PROVIDER)
    {
        return Err(invalid(
            "Python Run supports threaded execution only for fixed scalar spatial Q1 backward Euler",
        ));
    }
    Ok(plan)
}

#[cfg(test)]
mod tests {
    use super::*;
    use eqiora::api::ModelDocument;
    use eqiora::artifact::ModelEnvelope;
    use eqiora::solver::{LinearSolver, SolverPlan};
    use eqiora_numerics::{CommonAlgebraicPlan, CommonLinearRequest};

    #[test]
    fn replay_rejects_valid_threaded_plan_outside_python_run_support() {
        let document = ModelDocument::compile(
            "algebraic.eqi",
            "model M(){parameter p:1=4; variable w:1; relation balance{w=p;}}",
        )
        .unwrap();
        let model = ModelEnvelope::from_program(document.program()).unwrap();
        let workers = NonZeroUsize::MIN;
        let backend = execution_backend(
            REFERENCE_SOLVER_PROVIDER,
            RAYON_EXECUTION_PROVIDER,
            workers.get(),
        )
        .unwrap();
        let solver = SolverPlan::new(
            LinearSolver::BiConjugateGradientStabilized,
            1e-12,
            1e-14,
            NonZeroUsize::new(16).unwrap(),
        )
        .unwrap();
        let request = CommonLinearRequest::exact(solver, REFERENCE_SOLVER_PROVIDER)
            .unwrap()
            .with_execution(RAYON_EXECUTION_PROVIDER, workers);
        let plan = CommonAlgebraicPlan::resolve(
            &model,
            CommonSolvePolicy::Linear(request),
            None,
            &[],
            None,
            backend.as_ref(),
        )
        .unwrap();
        let bytes = ResolvedCommonPlan::Algebraic(Box::new(plan))
            .to_bytes()
            .unwrap();
        let error = decode_plan(&bytes).unwrap_err();
        assert!(
            error.message().contains(
                "Python Run supports threaded execution only for fixed scalar spatial Q1"
            )
        );
    }
}
