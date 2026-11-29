//! Solver lifetime retained by a differentiable Program and its evaluations.

use eqiora_solver::LinearSolverBackend;
use std::sync::Arc;

/// Linear solver used for primal acceptance, tangent solves and adjoint solves.
#[derive(Clone, Debug)]
pub enum DifferentiationBackend {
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

impl<B: LinearSolverBackend> From<&'static B> for DifferentiationBackend {
    fn from(backend: &'static B) -> Self {
        Self::Static(backend)
    }
}

impl From<&'static dyn LinearSolverBackend> for DifferentiationBackend {
    fn from(backend: &'static dyn LinearSolverBackend) -> Self {
        Self::Static(backend)
    }
}

impl<B: LinearSolverBackend + Send + 'static> From<Arc<B>> for DifferentiationBackend {
    fn from(backend: Arc<B>) -> Self {
        Self::Shared(backend)
    }
}

impl From<Arc<dyn LinearSolverBackend + Send + Sync>> for DifferentiationBackend {
    fn from(backend: Arc<dyn LinearSolverBackend + Send + Sync>) -> Self {
        Self::Shared(backend)
    }
}

#[cfg(all(test, feature = "rayon"))]
mod tests;
