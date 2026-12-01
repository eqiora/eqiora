//! Solver lifetime retained by a differentiable Program and its evaluations.

use eqiora_solver::LinearSolverBackend;
use std::sync::Arc;

/// Linear solver used for primal acceptance, tangent solves and adjoint solves.
#[derive(Clone, Debug)]
pub(super) enum DifferentiationBackend {
    /// A solver supplied for the lifetime of the process.
    Static(&'static dyn LinearSolverBackend),
    /// A run-owned solver shared with all evaluations that depend on it.
    Shared(Arc<dyn LinearSolverBackend + Send + Sync>),
}

impl AsRef<dyn LinearSolverBackend> for DifferentiationBackend {
    fn as_ref(&self) -> &(dyn LinearSolverBackend + 'static) {
        match self {
            Self::Static(backend) => *backend,
            Self::Shared(backend) => backend.as_ref(),
        }
    }
}

#[cfg(test)]
mod tests;
