//! Root common Plan resolution over an exact Model and applicable caller resources.

use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};

use eqiora::artifact::CanonicalModelArtifact;
use eqiora::backends::faer::FaerLinearSolver;
use eqiora_numerics::{
    CommonMethodRequest, CommonScopedSpatialPolicy, CommonSolvePolicy, CommonSpatialPlan,
    CommonSpatialPolicy, CommonTransientFlowPlan, ResolvedCommonPlan,
};
use pyo3::exceptions::PyTypeError;
use pyo3::prelude::*;
use pyo3::types::{PyAny, PyBytes, PyDict, PyModule, PyTuple};

use crate::error::{compatibility_error, validation_error};
use crate::meshing::PyMesh;
use crate::model::{PyModel, PyModelFieldRef};
use crate::model_io::{self, ArtifactFileSpec};

pub(crate) const AVAILABLE_TIME_BACKENDS: &[eqiora::time::TimeBackendCapabilities] = &[
    eqiora::backends::diffsol::DiffsolTimeBackend::CAPABILITIES,
    eqiora::backends::sundials::IdaTimeBackend::CAPABILITIES,
];

const PLAN_FILE_SPEC: ArtifactFileSpec = ArtifactFileSpec {
    artifact_name: "resolved Plan",
    extension: "eqplan",
    staging_name: "plan",
    // This is the pre-read counterpart of the canonical Plan decoder's bound.
    max_bytes: 256 * 1024 * 1024,
};

mod algebraic;
mod capability_view;
pub(crate) use capability_view::space_name;
mod compatible;
mod eigen;
mod enforcement;
pub(crate) mod harmonic;
#[cfg(feature = "experimental-jax-diffsoup")]
mod jax_heat;
use capability_view::{
    PyFormulationKind, PyFormulationSelectionMode, PyFormulationView, PyIncompressibleFlowPlanView,
    PySpatialPlanView, PyTimePlanView,
};
mod cost;
mod event_policy;
mod forward_policy;
mod policy;
use cost::{PySolverCandidateCost, PySolverCost};
mod registration;
pub(crate) mod solver_request;
use policy::{
    PyBackwardEuler, PyBdf, PyCellCentered, PyCellCenteredTpfa, PyEulerMaruyama,
    PyImplicitMidpoint, PyLinear, PyMiniP1, PyNewton, PyP1, PyPoissonEvents, PyPressureGauge2d,
    PyQ1, PyScopedSpatialBinding, PySolverPlanningObjective, PyTetrahedralEdge, PyTetrahedralFace,
    PyTsitouras45, ScopedSpatialKind, spatial_handle_from_request,
};
pub(crate) use registration::register;
mod scaling;
use scaling::{PyIncompressibleScales, PyIncompressibleScaling, PyIncompressibleScalingReceipt2d};
mod resolved_solve;
use resolved_solve::{PyResolvedLinear, PyResolvedNewton, solve_handles_from_native};
mod host_backend;
pub(crate) use host_backend::execution_backend;
mod resolved_execution;
use resolved_execution::PyResolvedExecution;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SpatialPolicy {
    Q1,
    TetrahedralEdge,
    TetrahedralFace,
    CellCenteredTpfa,
    MiniP1,
    CellCentered,
}

#[derive(Debug)]
enum SpatialHandle {
    Uniform(SpatialPolicy),
    Scoped(Vec<Py<PyScopedSpatialBinding>>),
}

#[derive(Debug)]
enum RequestedSolveHandle {
    Eigen(Py<eigen::PyHermitianEigen>),
    Linear(Py<PyLinear>),
    Newton(Py<PyNewton>),
}

#[derive(Debug)]
enum ResolvedSolveHandle {
    Eigen(Py<eigen::PyHermitianEigen>),
    Linear(Py<PyResolvedLinear>),
    Newton(Py<PyResolvedNewton>),
}

#[derive(Debug)]
enum TemporalHandle {
    BackwardEuler(Py<PyBackwardEuler>),
    Tsitouras45(Py<PyTsitouras45>),
    ImplicitMidpoint(Py<PyImplicitMidpoint>),
    Bdf(Py<PyBdf>),
    EulerMaruyama(Py<PyEulerMaruyama>),
    PoissonEvents(Py<PyPoissonEvents>),
}

/// Immutable common Plan owning one exact Model, Mesh, and effective policy set.
#[pyclass(name = "Plan", module = "eqiora._eqiora", frozen, skip_from_py_object)]
#[derive(Debug)]
pub(crate) struct PyPlan {
    native: ResolvedCommonPlan,
    model: Py<PyModel>,
    source_model: Option<Py<PyModel>>,
    mesh: Option<Py<PyMesh>>,
    spatial: Option<SpatialHandle>,
    requested_solve: Option<RequestedSolveHandle>,
    solve: Option<ResolvedSolveHandle>,
    temporal: Option<TemporalHandle>,
}

impl PyPlan {
    pub(crate) fn from_native_artifact(
        py: Python<'_>,
        native: ResolvedCommonPlan,
    ) -> PyResult<Self> {
        let model_bytes = native
            .model_artifact()
            .canonical_json()
            .map_err(|diagnostic| crate::error::internal_diagnostic_error(py, &[diagnostic]))?;
        let model = match model_io::decode_model(&model_bytes)
            .map_err(|diagnostics| crate::error::internal_diagnostic_error(py, &diagnostics))?
        {
            model_io::DecodedModel::Document(document) => PyModel::from_document(py, *document),
            model_io::DecodedModel::Deferred(artifact) => PyModel::from_artifact(py, artifact),
        }?;
        let model = Py::new(py, model)?;
        let mesh = native
            .authenticated_mesh()
            .map(|owner| PyMesh::from_authenticated(py, owner).and_then(|mesh| Py::new(py, mesh)))
            .transpose()?;
        let spatial = native
            .canonical_method_request()
            .map(|request| spatial_handle_from_request(py, native.model_digest(), request))
            .transpose()?;
        let (requested_solve, solve) = solve_handles_from_native(py, &native)?;
        let temporal = if let Some(temporal) = native.backward_euler() {
            Some(TemporalHandle::BackwardEuler(Py::new(
                py,
                PyBackwardEuler::from_native(temporal),
            )?))
        } else if let Some(temporal) = native.ode_temporal() {
            let data = policy::OdePolicyData::from_native(
                py,
                native.model_digest(),
                temporal.clone(),
                native.model_artifact(),
            )?;
            Some(match temporal.method() {
                eqiora::time::TimeMethod::Tsitouras45 => {
                    TemporalHandle::Tsitouras45(Py::new(py, PyTsitouras45 { data })?)
                }
                eqiora::time::TimeMethod::ImplicitMidpoint => {
                    TemporalHandle::ImplicitMidpoint(Py::new(py, PyImplicitMidpoint { data })?)
                }
                eqiora::time::TimeMethod::Bdf => TemporalHandle::Bdf(Py::new(py, PyBdf { data })?),
                _ => unreachable!("validated ODE policy"),
            })
        } else if let Some(depth) = native
            .as_time()
            .and_then(|plan| plan.euler_maruyama_depth())
        {
            Some(TemporalHandle::EulerMaruyama(Py::new(
                py,
                PyEulerMaruyama { depth },
            )?))
        } else if let Some(max_events) = native
            .as_time()
            .and_then(|plan| plan.poisson_event_budget())
        {
            Some(TemporalHandle::PoissonEvents(Py::new(
                py,
                PyPoissonEvents { max_events },
            )?))
        } else {
            None
        };
        Ok(Self {
            native,
            model,
            source_model: None,
            mesh,
            spatial,
            requested_solve,
            solve,
            temporal,
        })
    }

    pub(crate) fn with_source_model(
        mut self,
        py: Python<'_>,
        source: Py<PyModel>,
    ) -> PyResult<Self> {
        let original = harmonic::original_model(&self.native);
        let expected = original.unwrap_or_else(|| self.native.model_artifact());
        if source.borrow(py).artifact() != expected {
            return Err(validation_error(
                py,
                &[eqiora::Diagnostic::error(
                    eqiora::diagnostic::codes::INVALID_ARTIFACT,
                    "source Model differs from the resolved Plan's exact source artifact",
                )],
            ));
        }
        if original.is_none() {
            self.model = source.clone_ref(py);
        }
        self.source_model = Some(source);
        Ok(self)
    }

    pub(crate) fn model_handle(&self, py: Python<'_>) -> Py<PyModel> {
        self.model.clone_ref(py)
    }

    pub(crate) fn mesh_handle(&self, py: Python<'_>) -> Py<PyMesh> {
        self.mesh
            .as_ref()
            .expect("spatial common Plan owns an exact Mesh")
            .clone_ref(py)
    }

    pub(crate) fn transient_native(&self) -> Option<&CommonTransientFlowPlan> {
        match &self.native {
            ResolvedCommonPlan::TransientFlow(plan) => Some(plan),
            _ => None,
        }
    }

    pub(crate) fn linear_native(&self) -> Option<&CommonSpatialPlan> {
        match &self.native {
            ResolvedCommonPlan::Spatial(plan) => Some(plan),
            _ => None,
        }
    }

    pub(crate) fn native(&self) -> &ResolvedCommonPlan {
        &self.native
    }

    pub(crate) fn package_compilation_digest_value(
        &self,
        py: Python<'_>,
    ) -> PyResult<Option<String>> {
        self.source_model.as_ref().map_or(Ok(None), |source| {
            source
                .borrow(py)
                .package_compilation_digest_value()
                .map_err(|diagnostic| validation_error(py, &[diagnostic]))
        })
    }
}

#[pymethods]
impl PyPlan {
    #[cfg(feature = "experimental-jax-diffsoup")]
    fn _experimental_jax_heat_export<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        jax_heat::export(self, py)
    }

    #[cfg(feature = "experimental-jax-diffsoup")]
    fn _experimental_jax_heat_native_coefficients(
        &self,
        py: Python<'_>,
        t: f64,
    ) -> PyResult<Vec<Vec<Vec<f64>>>> {
        self.linear_native()
            .ok_or_else(|| PyTypeError::new_err("expected a spatial Plan"))?
            .experimental_jax_heat_native_coefficients(t)
            .map_err(|d| validation_error(py, &[d]))
    }

    #[cfg(feature = "experimental-jax-diffsoup")]
    fn _experimental_jax_heat_native_residual(
        &self,
        py: Python<'_>,
        t: f64,
        state: Vec<f64>,
        rate: Vec<f64>,
    ) -> PyResult<Vec<f64>> {
        self.linear_native()
            .ok_or_else(|| PyTypeError::new_err("expected a spatial Plan"))?
            .experimental_jax_heat_native_residual(t, &state, &rate)
            .map_err(|d| validation_error(py, &[d]))
    }

    /// Return a new Plan resolved for this explicit relative Run schedule.
    ///
    /// Supports autonomous real scalar Q1 BackwardEuler with positive own storage.
    /// Construct State from the returned Plan and use its matching Run schedule.
    /// The schedule replaces cost-horizon forecasts while retaining exact manual
    /// controls. Execution never reranks; changed work requires explicit replanning.
    #[pyo3(signature = (*, steps, output_steps))]
    fn for_run(&self, py: Python<'_>, steps: usize, output_steps: Vec<usize>) -> PyResult<Self> {
        let backend = host_backend::replan_backend(&self.native)
            .map_err(|diagnostic| validation_error(py, &[diagnostic]))?;
        let native = self
            .native
            .for_run(steps, output_steps, backend.as_ref())
            .map_err(|diagnostic| validation_error(py, &[diagnostic]))?;
        let plan = Self::from_native_artifact(py, native)?;
        match &self.source_model {
            Some(source) => plan.with_source_model(py, source.clone_ref(py)),
            None => Ok(plan),
        }
    }

    /// Original real Model retained by a harmonic response restriction.
    #[getter]
    fn harmonic_original_model(&self, py: Python<'_>) -> PyResult<Option<Py<PyModel>>> {
        let Some(original) = harmonic::original_model(&self.native) else {
            return Ok(None);
        };
        if let Some(source) = &self.source_model {
            return Ok(Some(source.clone_ref(py)));
        }
        PyModel::from_artifact(py, original.clone())
            .and_then(|model| Py::new(py, model))
            .map(Some)
    }

    /// Named exact original/derived Field pairs in the declared amplitude order.
    #[getter]
    fn harmonic_amplitudes(&self, py: Python<'_>) -> PyResult<Py<PyTuple>> {
        harmonic::amplitudes(py, &self.native)
    }

    /// Positive angular frequency in inverse seconds, distinct from cyclic frequency.
    #[getter]
    fn harmonic_angular_frequency(&self) -> Option<f64> {
        match &self.native {
            ResolvedCommonPlan::Algebraic(plan) => plan.harmonic_angular_frequency(),
            ResolvedCommonPlan::Spatial(plan) => plan.harmonic_angular_frequency(),
            _ => None,
        }
    }

    /// Explicit finite mathematical enforcement, separate from the Model.
    #[getter]
    fn enforcement(&self, py: Python<'_>) -> PyResult<Option<Py<PyAny>>> {
        enforcement::from_plan(py, self)
    }

    /// Canonical self-contained bytes of this complete resolved Plan.
    fn to_bytes<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyBytes>> {
        self.native
            .to_bytes()
            .map(|bytes| PyBytes::new(py, &bytes))
            .map_err(|diagnostic| validation_error(py, &[diagnostic]))
    }

    /// Decode and independently resolve one exact self-contained Plan.
    #[staticmethod]
    fn from_bytes(py: Python<'_>, data: &[u8]) -> PyResult<Self> {
        host_backend::decode_plan(data)
            .map_err(|diagnostic| validation_error(py, &[diagnostic]))
            .and_then(|native| Self::from_native_artifact(py, native))
    }

    /// Atomically write this exact resolved Plan to an `.eqplan` file.
    fn write(&self, py: Python<'_>, path: &Bound<'_, PyAny>) -> PyResult<()> {
        let path = model_io::unicode_artifact_path(py, path)?;
        let bytes = self
            .native
            .to_bytes()
            .map_err(|diagnostic| validation_error(py, &[diagnostic]))?;
        py.detach(move || model_io::write_artifact_bytes(&path, &bytes, PLAN_FILE_SPEC))
            .map_err(|diagnostic| compatibility_error(py, &[diagnostic]))
    }

    /// Read and independently resolve one exact canonical `.eqplan` file.
    #[staticmethod]
    fn read(py: Python<'_>, path: &Bound<'_, PyAny>) -> PyResult<Self> {
        let path = model_io::unicode_artifact_path(py, path)?;
        let native = py
            .detach(move || {
                let bytes = model_io::read_artifact_bytes(&path, PLAN_FILE_SPEC)?;
                host_backend::decode_plan(&bytes)
            })
            .map_err(|diagnostic| compatibility_error(py, &[diagnostic]))?;
        Self::from_native_artifact(py, native)
    }

    #[getter]
    fn identity(&self) -> &str {
        self.native.identity()
    }
    #[getter]
    fn model_id(&self) -> &str {
        self.native.model_id()
    }
    #[getter]
    fn model_digest(&self) -> &str {
        self.native.model_digest()
    }
    #[getter]
    fn model_revision(&self) -> u64 {
        self.native.model_revision()
    }
    #[getter]
    fn package_compilation_digest(&self, py: Python<'_>) -> PyResult<Option<String>> {
        self.package_compilation_digest_value(py)
    }
    #[getter]
    fn geometry_digest(&self) -> Option<&str> {
        self.native.geometry_digest()
    }
    #[getter]
    fn mesh_digest(&self) -> Option<&str> {
        self.native.mesh_digest()
    }
    #[getter]
    fn correspondence_digest(&self) -> Option<&str> {
        self.native.correspondence_digest()
    }
    #[getter]
    fn production_digest(&self) -> Option<&str> {
        self.native.production_digest()
    }
    #[getter]
    fn realization_digest(&self) -> Option<&str> {
        self.native.realization_digest()
    }
    #[getter]
    fn model(&self, py: Python<'_>) -> Py<PyModel> {
        self.model.clone_ref(py)
    }
    #[getter]
    fn mesh(&self, py: Python<'_>) -> Option<Py<PyMesh>> {
        self.mesh.as_ref().map(|mesh| mesh.clone_ref(py))
    }
    #[getter]
    fn formulation(&self, py: Python<'_>) -> PyResult<Option<Py<PyFormulationView>>> {
        let description = self.native.formulation();
        description
            .map(|description| {
                Py::new(
                    py,
                    PyFormulationView::from_native(
                        description,
                        self.native.model_digest().to_owned(),
                    ),
                )
            })
            .transpose()
    }
    #[getter]
    fn capability(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        match &self.native {
            ResolvedCommonPlan::Eigen(plan) => eigen::view(py, plan),
            ResolvedCommonPlan::Algebraic(plan) => algebraic::view(py, plan),
            ResolvedCommonPlan::Time(_) => Py::new(
                py,
                PyTimePlanView {
                    backend: self.native.solver_backend(),
                    backend_version: self.native.solver_backend_version(),
                },
            )
            .map(Py::into_any),
            ResolvedCommonPlan::Spatial(plan) => {
                let tpfa = matches!(
                    self.native.canonical_method_request(),
                    Some(
                        CommonMethodRequest::Uniform(CommonSpatialPolicy::CellCenteredTpfa)
                            | CommonMethodRequest::Exact {
                                spatial: CommonSpatialPolicy::CellCenteredTpfa,
                                ..
                            }
                    )
                );
                Py::new(
                    py,
                    PySpatialPlanView {
                        fields: plan
                            .fields()
                            .map(|(field, _)| {
                                PyModelFieldRef::from_exact(
                                    plan.model_digest().to_owned(),
                                    field.ulid().to_string(),
                                )
                            })
                            .collect(),
                        coefficient_sampling: if tpfa {
                            "facet-centroid"
                        } else {
                            "quadrature-point"
                        },
                        face_coefficient_policy: if tpfa {
                            "direct-centroid-evaluation"
                        } else {
                            "not-applicable"
                        },
                    },
                )
                .map(Py::into_any)
            }
            ResolvedCommonPlan::SteadyStokes(plan) => Py::new(
                py,
                PyIncompressibleFlowPlanView {
                    kind: "steady-stokes",
                    velocity: PyModelFieldRef::from_exact(
                        plan.model_digest().to_owned(),
                        plan.velocity_field_id().to_owned(),
                    ),
                    pressure: PyModelFieldRef::from_exact(
                        plan.model_digest().to_owned(),
                        plan.pressure_field_id().to_owned(),
                    ),
                    velocity_space: space_name(plan.velocity_space()),
                    pressure_space: space_name(plan.pressure_space()),
                    pressure_gauge: Some(plan.gauge().into()),
                    scaling: Py::new(py, PyIncompressibleScales::from_native(plan.scales()))?,
                    scaling_receipt: Py::new(
                        py,
                        PyIncompressibleScalingReceipt2d::from_native(
                            plan.scaling_receipt().clone(),
                        ),
                    )?,
                },
            )
            .map(Py::into_any),
            ResolvedCommonPlan::TransientFlow(plan) => Py::new(
                py,
                PyIncompressibleFlowPlanView {
                    kind: "transient-incompressible-flow",
                    velocity: PyModelFieldRef::from_exact(
                        plan.model_digest().to_owned(),
                        plan.velocity_field_id().to_owned(),
                    ),
                    pressure: PyModelFieldRef::from_exact(
                        plan.model_digest().to_owned(),
                        plan.pressure_field_id().to_owned(),
                    ),
                    velocity_space: space_name(plan.velocity_space()),
                    pressure_space: space_name(plan.pressure_space()),
                    pressure_gauge: Some(plan.gauge().into()),
                    scaling: Py::new(py, PyIncompressibleScales::from_native(plan.scales()))?,
                    scaling_receipt: Py::new(
                        py,
                        PyIncompressibleScalingReceipt2d::from_native(
                            plan.scaling_receipt().clone(),
                        ),
                    )?,
                },
            )
            .map(Py::into_any),
        }
    }
    #[getter]
    fn fields(&self, py: Python<'_>) -> PyResult<Py<PyTuple>> {
        let model_digest = self.native.model_digest().to_owned();
        let fields = match &self.native {
            ResolvedCommonPlan::Eigen(plan) => [plan.mode_field(), plan.eigenvalue_field()]
                .into_iter()
                .chain(
                    plan.coordinate_embeddings()
                        .map(|(_, _, coordinate, _)| coordinate),
                )
                .map(|field| {
                    PyModelFieldRef::from_exact(model_digest.clone(), field.ulid().to_string())
                })
                .collect(),
            ResolvedCommonPlan::Algebraic(plan) => plan
                .symbols()
                .iter()
                .filter_map(|symbol| {
                    if let eqiora::kernel::SymbolRef::Field(field) = symbol {
                        Some(PyModelFieldRef::from_exact(
                            model_digest.clone(),
                            field.ulid().to_string(),
                        ))
                    } else {
                        None
                    }
                })
                .collect(),
            ResolvedCommonPlan::Time(plan) => plan
                .state_coordinates()
                .filter_map(|coordinate| {
                    (coordinate.derivative_order() == 0
                        && coordinate.component() == 0
                        && !coordinate.is_imaginary())
                    .then_some(coordinate.field())
                })
                .map(|field| PyModelFieldRef::from_exact(model_digest.clone(), field.to_string()))
                .collect(),
            ResolvedCommonPlan::Spatial(plan) => plan
                .fields()
                .map(|(field, _)| {
                    PyModelFieldRef::from_exact(model_digest.clone(), field.ulid().to_string())
                })
                .collect(),
            ResolvedCommonPlan::SteadyStokes(plan) => vec![
                PyModelFieldRef::from_exact(
                    model_digest.clone(),
                    plan.velocity_field_id().to_owned(),
                ),
                PyModelFieldRef::from_exact(model_digest, plan.pressure_field_id().to_owned()),
            ],
            ResolvedCommonPlan::TransientFlow(plan) => vec![
                PyModelFieldRef::from_exact(
                    model_digest.clone(),
                    plan.velocity_field_id().to_owned(),
                ),
                PyModelFieldRef::from_exact(model_digest, plan.pressure_field_id().to_owned()),
            ],
        };
        Ok(PyTuple::new(py, fields)?.unbind())
    }
    /// Exact Mesh (dimension, index) entities in one linear Field's coefficient order.
    #[pyo3(signature = (field, /))]
    fn field_coefficient_entities(
        &self,
        py: Python<'_>,
        field: PyRef<'_, PyModelFieldRef>,
    ) -> PyResult<Py<PyTuple>> {
        compatible::entities(py, self, &field)
    }

    /// Independent vertex-gradient columns with oriented edge entries; not a whole-operator nullspace claim.
    #[pyo3(signature = (field, /))]
    fn field_gradient_modes(
        &self,
        py: Python<'_>,
        field: PyRef<'_, PyModelFieldRef>,
    ) -> PyResult<Py<PyDict>> {
        compatible::gradient_modes(py, self, &field)
    }

    /// Exact face-integrated curl or cell-integrated divergence rows on this Field's support.
    #[pyo3(signature = (field, /))]
    fn field_exterior_derivative(
        &self,
        py: Python<'_>,
        field: PyRef<'_, PyModelFieldRef>,
    ) -> PyResult<Py<PyDict>> {
        compatible::exterior_derivative(py, self, &field)
    }

    #[getter]
    fn spatial(&self, py: Python<'_>) -> PyResult<Option<Py<PyAny>>> {
        self.spatial
            .as_ref()
            .map(|spatial| match spatial {
                SpatialHandle::Uniform(SpatialPolicy::TetrahedralEdge) => {
                    Py::new(py, PyTetrahedralEdge).map(Py::into_any)
                }
                SpatialHandle::Uniform(SpatialPolicy::TetrahedralFace) => {
                    Py::new(py, PyTetrahedralFace).map(Py::into_any)
                }
                SpatialHandle::Uniform(SpatialPolicy::Q1) => Py::new(py, PyQ1).map(Py::into_any),
                SpatialHandle::Uniform(SpatialPolicy::CellCenteredTpfa) => {
                    Py::new(py, PyCellCenteredTpfa).map(Py::into_any)
                }
                SpatialHandle::Uniform(SpatialPolicy::MiniP1) => {
                    Py::new(py, PyMiniP1).map(Py::into_any)
                }
                SpatialHandle::Uniform(SpatialPolicy::CellCentered) => {
                    Py::new(py, PyCellCentered).map(Py::into_any)
                }
                SpatialHandle::Scoped(values) => {
                    PyTuple::new(py, values.iter().map(|value| value.clone_ref(py)))
                        .map(|value| value.unbind().into_any())
                }
            })
            .transpose()
    }
    #[getter]
    fn solve(&self, py: Python<'_>) -> Option<Py<PyAny>> {
        self.solve.as_ref().map(|solve| match solve {
            ResolvedSolveHandle::Eigen(value) => value.clone_ref(py).into_any(),
            ResolvedSolveHandle::Linear(value) => value.clone_ref(py).into_any(),
            ResolvedSolveHandle::Newton(value) => value.clone_ref(py).into_any(),
        })
    }
    #[getter]
    fn requested_solve(&self, py: Python<'_>) -> Option<Py<PyAny>> {
        self.requested_solve.as_ref().map(|solve| match solve {
            RequestedSolveHandle::Eigen(value) => value.clone_ref(py).into_any(),
            RequestedSolveHandle::Linear(value) => value.clone_ref(py).into_any(),
            RequestedSolveHandle::Newton(value) => value.clone_ref(py).into_any(),
        })
    }
    #[getter]
    fn temporal(&self, py: Python<'_>) -> Option<Py<PyAny>> {
        self.temporal.as_ref().map(|value| match value {
            TemporalHandle::BackwardEuler(value) => value.clone_ref(py).into_any(),
            TemporalHandle::Tsitouras45(value) => value.clone_ref(py).into_any(),
            TemporalHandle::ImplicitMidpoint(value) => value.clone_ref(py).into_any(),
            TemporalHandle::Bdf(value) => value.clone_ref(py).into_any(),
            TemporalHandle::EulerMaruyama(value) => value.clone_ref(py).into_any(),
            TemporalHandle::PoissonEvents(value) => value.clone_ref(py).into_any(),
        })
    }
    #[getter]
    fn execution(&self, py: Python<'_>) -> PyResult<Py<PyResolvedExecution>> {
        Py::new(py, PyResolvedExecution::from_plan(&self.native))
    }
    fn __eq__(&self, other: &Bound<'_, PyAny>) -> bool {
        other
            .extract::<PyRef<'_, Self>>()
            .is_ok_and(|other| self.identity() == other.identity())
    }
    fn __hash__(&self) -> isize {
        let mut hasher = DefaultHasher::new();
        self.identity().hash(&mut hasher);
        hasher.finish() as isize
    }
    fn __repr__(&self) -> String {
        format!(
            "Plan(identity={:?}, model_digest={:?}, mesh_digest={:?})",
            self.identity(),
            self.model_digest(),
            self.mesh_digest()
        )
    }
}

mod resolution;
use resolution::resolve_plan;

#[cfg(test)]
#[path = "common_plan/tests.rs"]
mod tests;
