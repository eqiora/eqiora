//! Typed inspection of the execution policy selected by root resolution.

use pyo3::prelude::*;

/// Exact scalar, layout, schedule, provider, and placement selected for execution.
#[pyclass(
    name = "ResolvedExecution",
    module = "eqiora._eqiora",
    frozen,
    skip_from_py_object
)]
#[derive(Debug)]
pub(crate) struct PyResolvedExecution {
    provider: eqiora::solver::ExecutionProvider,
    workers: usize,
}

impl PyResolvedExecution {
    pub(super) fn from_plan(plan: &eqiora_numerics::ResolvedCommonPlan) -> Self {
        let (provider, workers) = plan
            .linear_execution_provider()
            .unwrap_or((eqiora::solver::SERIAL_EXECUTION_PROVIDER, 1));
        Self { provider, workers }
    }
}

#[pymethods]
impl PyResolvedExecution {
    #[getter]
    const fn scalar_type(&self) -> &'static str {
        "f64"
    }
    #[getter]
    const fn vector_layout(&self) -> &'static str {
        "replicated"
    }
    #[getter]
    const fn schedule(&self) -> &'static str {
        "offline"
    }
    #[getter]
    const fn provider(&self) -> &'static str {
        self.provider.id().as_str()
    }
    #[getter]
    const fn provider_version(&self) -> &'static str {
        self.provider.implementation_version()
    }
    #[getter]
    fn placement(&self) -> &'static str {
        if self.provider == eqiora::solver::SERIAL_EXECUTION_PROVIDER {
            "host-serial"
        } else {
            "host-threaded"
        }
    }
    #[getter]
    const fn workers(&self) -> usize {
        self.workers
    }
    fn __repr__(&self) -> String {
        format!(
            "ResolvedExecution(provider='{}', placement='{}', workers={})",
            self.provider(),
            self.placement(),
            self.workers
        )
    }
}
