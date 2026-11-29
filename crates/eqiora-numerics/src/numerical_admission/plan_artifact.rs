//! Canonical, self-contained persistence for one resolved common Plan.

use std::num::NonZeroUsize;

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD as BASE64_STANDARD;
use eqiora_artifact::{ModelDecoderLimits, ModelEnvelope};
use eqiora_core::entity::kinds;
use eqiora_core::{Entity, Id};
use eqiora_realization::{NonlinearSolvePlan, PortableRealizationGraph};
use eqiora_solver::{LinearSolverBackend, SolverPlanningObjective};
use eqiora_time::TimeBackendCapabilities;
use serde::{Deserialize, Serialize};
use ulid::Ulid;

use crate::common_ode::CommonOdePolicy;

use super::*;
mod eigen;
mod enforcement;
mod residual_scaling;
mod scaling;
use eigen::WireEigenRequest;
use residual_scaling::WireResidualScale;
pub(super) use residual_scaling::bytes as residual_scaling_bytes;
use scaling::{WireScalingRequest, scaling_request};
mod linear;
use enforcement::WireEnforcement;
pub(crate) use linear::solve_intent_bytes;
use linear::{WireLinearControls, wire_solve};
mod event_policy;
mod forward_policy;
mod temporal;
use event_policy::WireEventPolicy;
use forward_policy::WireForwardSensitivity;
use temporal::{WireTemporal, WireTimeBackend, temporal_request};

const SCHEMA: &str = "eqiora.resolved-common-plan/v27";
const ENCODING: &str = "canonical-json-rfc8259-v1";
const MAX_BYTES: usize = 256 * 1024 * 1024;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
enum WirePlanFamily {
    Eigen,
    Algebraic,
    Time,
    Spatial,
    SteadyStokes,
    TransientFlow,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
enum WireSpatialPolicy {
    TetrahedralEdge,
    TetrahedralFace,
    Q1,
    P1,
    CellCenteredTpfa,
    MiniP1,
    CellCentered,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "kebab-case", deny_unknown_fields)]
enum WireSpatialRequest {
    Uniform {
        policy: WireSpatialPolicy,
    },
    Scoped {
        bindings: Vec<WireScopedSpatialPolicy>,
    },
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct WireScopedSpatialPolicy {
    domain_ulid: String,
    policy: WireSpatialPolicy,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
enum WireFormulation {
    FiniteHermitianPencil,
    FirstOrderEvolution,
    /// Restriction of fixed-domain real LTI mathematics to a declared harmonic response.
    HarmonicResponse,
    PrimalGalerkin,
    MixedGalerkin,
    IntegralConservative,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct WireNonlinearControls {
    relative_tolerance: f64,
    absolute_tolerance: f64,
    maximum_iterations: usize,
    maximum_line_search_steps: usize,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "kebab-case", deny_unknown_fields)]
enum WireSolve {
    Linear {
        linear: WireLinearControls,
    },
    Newton {
        linear: WireLinearControls,
        nonlinear: WireNonlinearControls,
    },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct WireResolvedCommonPlan {
    schema: String,
    encoding: String,
    family: WirePlanFamily,
    identity: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    run_planning: Option<super::run_planning::WireRunPlanning>,
    model_base64: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    mesh_base64: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    spatial: Option<WireSpatialRequest>,
    #[serde(skip_serializing_if = "Option::is_none")]
    requested_formulation: Option<WireFormulation>,
    #[serde(skip_serializing_if = "Option::is_none")]
    effective_formulation: Option<WireFormulation>,
    #[serde(skip_serializing_if = "Option::is_none")]
    authored_formulation_base64: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    scaling: Option<WireScalingRequest>,
    #[serde(skip_serializing_if = "Option::is_none")]
    solve: Option<WireSolve>,
    #[serde(skip_serializing_if = "Option::is_none")]
    spectral: Option<WireEigenRequest>,
    #[serde(skip_serializing_if = "Option::is_none")]
    temporal: Option<WireTemporal>,
    #[serde(skip_serializing_if = "Option::is_none")]
    time_backend: Option<WireTimeBackend>,
    #[serde(skip_serializing_if = "Option::is_none")]
    enforcement: Option<WireEnforcement>,
    #[serde(skip_serializing_if = "Option::is_none")]
    residual_scales: Option<Vec<WireResidualScale>>,
    backend: String,
    backend_version: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    realization_base64: Option<String>,
}

/// Reuse the canonical solver-intent projection when binding requested provenance.
pub(super) fn linear_request_bytes(request: CommonLinearRequest) -> Result<Vec<u8>, Diagnostic> {
    serde_json::to_vec(&WireLinearControls::from(request))
        .map_err(|error| invalid(format!("cannot encode original linear request: {error}")))
}

impl ResolvedCommonPlan {
    /// Exact canonical Model root owned by this Plan.
    #[must_use]
    pub fn model_artifact(&self) -> &ModelEnvelope {
        plan_model_artifact(self)
    }

    /// Exact authenticated Mesh root owned by a spatial Plan.
    #[must_use]
    pub fn authenticated_mesh(&self) -> Option<AuthenticatedCommonMesh> {
        plan_authenticated_mesh(self)
    }

    /// Canonical numerical-method request that reproduces this resolved Plan.
    #[must_use]
    pub fn canonical_method_request(&self) -> Option<CommonMethodRequest> {
        let mut request = match self {
            Self::Eigen(_) | Self::Algebraic(_) | Self::Time(_) => return None,
            Self::Spatial(plan) => match plan.spatial_request() {
                CommonSpatialRequest::Uniform(policy) => CommonMethodRequest::Uniform(policy),
                CommonSpatialRequest::Scoped(bindings) => CommonMethodRequest::Scoped(bindings),
            },
            Self::SteadyStokes(_) => CommonMethodRequest::Uniform(CommonSpatialPolicy::MiniP1),
            Self::TransientFlow(plan) => {
                CommonMethodRequest::Uniform(match plan.admission.spatial {
                    NativeSpatialPolicy::TransientMiniP1(_) => CommonSpatialPolicy::MiniP1,
                    NativeSpatialPolicy::TransientCellCentered(_) => {
                        CommonSpatialPolicy::CellCentered
                    }
                    _ => unreachable!("transient Plan retains a transient spatial policy"),
                })
            }
        };
        if let Some(description) = self.formulation()
            && description.requested() == FormulationSelectionMode::Exact
        {
            let CommonMethodRequest::Uniform(spatial) = request else {
                unreachable!("exact formulation is admitted only for a uniform method")
            };
            request = CommonMethodRequest::Exact {
                spatial,
                formulation: description.effective(),
            };
        }
        Some(request)
    }

    /// Original canonical solve request. A Run context separately rederives its workload forecast.
    #[must_use]
    pub fn canonical_solve_request(&self) -> Option<CommonSolvePolicy> {
        if let Self::Spatial(plan) = self
            && let Some(context) = &plan.run_planning
        {
            return Some(CommonSolvePolicy::Linear(context.request.clone()));
        }
        let solver = self.effective_solver()?;
        let linear = match self.solver_planning_objective() {
            None => CommonLinearRequest::exact(
                solver.clone(),
                self.linear_solver_provider()
                    .expect("a spatial solver retains its exact provider"),
            ),
            Some(objective) => CommonLinearRequest::program_controlled(
                solver.relative_tolerance(),
                solver.absolute_tolerance(),
                solver.maximum_iterations(),
                objective,
            ),
        }
        .expect("resolved Plan retains validated linear controls");
        let policy = self
            .linear_policy()
            .expect("linear Plan retains its execution");
        let linear = match policy
            .planning_profile
            .as_ref()
            .and_then(|profile| profile.requested_preconditioner())
        {
            Some(preconditioner) => linear.with_preconditioner(preconditioner.clone()),
            None => linear,
        };
        let linear = linear.with_execution(policy.execution, policy.workers);
        let linear = match self
            .linear_policy()
            .and_then(|policy| policy.planning_profile.as_ref())
            .and_then(|profile| profile.cost_request())
        {
            Some(cost) => linear.with_cost(cost),
            None => linear,
        };
        Some(match self {
            Self::TransientFlow(plan) => CommonSolvePolicy::Newton {
                nonlinear: plan.nonlinear(),
                linear,
            },
            Self::Eigen(_) => unreachable!("eigen Plan has no effective linear solver"),
            Self::Time(plan) => match plan.as_ode().expect("implicit ODE solver").nonlinear {
                Some(nonlinear) => CommonSolvePolicy::Newton { nonlinear, linear },
                None => CommonSolvePolicy::Linear(linear),
            },
            Self::Algebraic(plan) => match plan.nonlinear() {
                Some(nonlinear) => CommonSolvePolicy::Newton { nonlinear, linear },
                None => CommonSolvePolicy::Linear(linear),
            },
            Self::Spatial(plan) => match plan.admission.nonlinear {
                Some(nonlinear) => CommonSolvePolicy::Newton { nonlinear, linear },
                None => CommonSolvePolicy::Linear(linear),
            },
            Self::SteadyStokes(_) => CommonSolvePolicy::Linear(linear),
        })
    }

    /// Explicit system scaling, or the manual subset of a flow scaling selection.
    /// Returns `None` for dimensional linear systems and fully automatic flow scaling.
    #[must_use]
    pub fn canonical_scaling_request(&self) -> Option<CommonScalingRequest> {
        if let Self::Spatial(plan) = self {
            return match &plan.admission.system_scaling {
                eqiora_realization::SystemScaling::Dimensional => None,
                eqiora_realization::SystemScaling::SymmetricCongruence(scales) => {
                    Some(CommonScalingRequest::SymmetricCongruence(scales.clone()))
                }
            };
        }
        let wire = scaling_request(self)?;
        wire.to_native()
            .expect("resolved Plan retains valid scaling values")
            .map(CommonScalingRequest::Incompressible)
    }

    /// Whether this Plan's States carry physical model Time.
    #[must_use]
    pub const fn is_temporal(&self) -> bool {
        match self {
            Self::Time(_) | Self::TransientFlow(_) => true,
            Self::Spatial(plan) => plan.admission.temporal.is_some(),
            Self::Eigen(_) | Self::Algebraic(_) | Self::SteadyStokes(_) => false,
        }
    }

    /// Backward-Euler policy owned by a spatial transient Plan.
    #[must_use]
    pub const fn backward_euler(&self) -> Option<DynQuantity> {
        match self {
            Self::Spatial(plan) => match &plan.admission.temporal {
                Some(policy) => policy.as_backward_euler(),
                None => None,
            },
            Self::TransientFlow(plan) => Some(plan.temporal()),
            Self::Eigen(_) | Self::Algebraic(_) | Self::Time(_) | Self::SteadyStokes(_) => None,
        }
    }

    /// Controls for continuous time integration, independent of Mesh ownership.
    #[must_use]
    pub fn ode_temporal(&self) -> Option<&CommonOdePolicy> {
        match self {
            Self::Time(plan) => plan.as_ode().map(|plan| plan.temporal()),
            Self::Spatial(plan) => plan
                .admission
                .temporal
                .as_ref()
                .and_then(CommonTemporalPolicy::as_ode),
            Self::Eigen(_)
            | Self::Algebraic(_)
            | Self::SteadyStokes(_)
            | Self::TransientFlow(_) => None,
        }
    }

    /// Resolve a new Model using this stationary Plan's retained numerical requests and Mesh.
    ///
    /// This replays the selected authored form against the supplied Model, including a fresh
    /// harmonic reduction. It does not establish that the supplied Model is a Parameter-only
    /// edit; callers own that proof. The ordinary resolver rechecks numerical admission.
    pub fn resolve_parameter_model(
        &self,
        model: &ModelEnvelope,
        backend: &dyn LinearSolverBackend,
    ) -> Result<Self, Diagnostic> {
        if !matches!(self, Self::Algebraic(_) | Self::Spatial(_))
            || self.backward_euler().is_some()
            || self.ode_temporal().is_some()
        {
            return Err(invalid(
                "numerical request replay requires a stationary Plan",
            ));
        }
        let mut wire = WireResolvedCommonPlan::from_plan(self)?;
        wire.model_base64 = encode(&model.canonical_json()?);
        wire.resolve(backend, &[])
    }

    /// Encode this complete resolved Plan and its exact replay roots.
    pub fn to_bytes(&self) -> Result<Vec<u8>, Diagnostic> {
        serde_json::to_vec(&WireResolvedCommonPlan::from_plan(self)?).map_err(|error| {
            invalid(format!(
                "cannot encode resolved common Plan artifact: {error}"
            ))
        })
    }

    /// Decode and independently resolve one exact self-contained Plan.
    ///
    /// The caller supplies external linear and adaptive-time providers. Fixed-step
    /// midpoint uses the built-in host implementation. Exact identities and
    /// versions must reproduce the persisted Plan. Exactly one supplied adaptive
    /// provider must match; missing or ambiguous matches are rejected.
    pub fn from_bytes(
        bytes: &[u8],
        linear_backend: &dyn LinearSolverBackend,
        time_backend: &[TimeBackendCapabilities],
    ) -> Result<Self, Diagnostic> {
        Self::decode_for_replay(bytes)?.resolve(linear_backend, time_backend)
    }

    /// Read a bounded Plan artifact to select the caller's execution resources before replay.
    ///
    /// # Errors
    /// Returns a diagnostic for oversized or malformed input or an unsupported header.
    pub fn decode_for_replay(bytes: &[u8]) -> Result<CommonPlanReplay<'_>, Diagnostic> {
        if bytes.len() > MAX_BYTES {
            return Err(invalid(format!(
                "resolved common Plan has {} bytes, exceeding the {MAX_BYTES} byte limit",
                bytes.len()
            )));
        }
        let wire: WireResolvedCommonPlan = serde_json::from_slice(bytes)
            .map_err(|error| invalid(format!("invalid resolved common Plan JSON: {error}")))?;
        wire.validate_header()?;
        Ok(CommonPlanReplay { bytes, wire })
    }
}

/// Parsed Plan artifact awaiting resolution against the caller's actual providers.
pub struct CommonPlanReplay<'a> {
    bytes: &'a [u8],
    wire: WireResolvedCommonPlan,
}

impl CommonPlanReplay<'_> {
    /// Match the recorded execution release and worker count to a known host provider.
    /// The caller can use these requested resources to construct a run-owned pool.
    ///
    /// # Errors
    /// Rejects an unavailable release or invalid worker count.
    pub fn linear_execution(
        &self,
        available: &[ExecutionProvider],
    ) -> Result<Option<(ExecutionProvider, NonZeroUsize)>, Diagnostic> {
        self.wire
            .solve
            .as_ref()
            .map(|solve| match solve {
                WireSolve::Linear { linear } | WireSolve::Newton { linear, .. } => {
                    linear.execution_request(available)
                }
            })
            .transpose()
    }

    /// Replay the complete numerical request and verify its canonical artifact.
    ///
    /// # Errors
    /// Returns a diagnostic for an incompatible backend, mismatched identity or noncanonical bytes.
    pub fn resolve(
        self,
        linear_backend: &dyn LinearSolverBackend,
        time_backend: &[TimeBackendCapabilities],
    ) -> Result<ResolvedCommonPlan, Diagnostic> {
        let mut resolved = self.wire.resolve(linear_backend, time_backend)?;
        if let Some(context) = &self.wire.run_planning {
            resolved =
                resolved.for_run(context.steps, context.output_steps.clone(), linear_backend)?;
        }
        if resolved.to_bytes()? != self.bytes {
            return Err(invalid(
                "resolved common Plan bytes are not the canonical encoding of their content",
            ));
        }
        Ok(resolved)
    }
}

impl WireResolvedCommonPlan {
    fn from_plan(plan: &ResolvedCommonPlan) -> Result<Self, Diagnostic> {
        let model = plan
            .as_algebraic()
            .and_then(|plan| plan.harmonic_original_model())
            .or_else(|| {
                plan.as_spatial()
                    .and_then(|plan| plan.harmonic_original_model())
            })
            .unwrap_or_else(|| plan_model_artifact(plan))
            .canonical_json()?;
        let mesh = plan_authenticated_mesh(plan)
            .map(|mesh| mesh.to_bytes().map(|bytes| encode(&bytes)))
            .transpose()?;
        let graph = portable_graph(plan)
            .map(|graph| graph.to_bytes().map(|bytes| encode(&bytes)))
            .transpose()?;
        let description = plan.formulation();
        Ok(Self {
            schema: SCHEMA.to_owned(),
            encoding: ENCODING.to_owned(),
            family: family(plan),
            identity: plan.identity().to_owned(),
            run_planning: plan
                .as_spatial()
                .and_then(|plan| plan.run_planning.as_ref())
                .map(|context| context.wire.clone()),
            model_base64: encode(&model),
            mesh_base64: mesh,
            spatial: spatial_request(plan),
            requested_formulation: description.as_ref().and_then(|description| {
                (description.requested() == FormulationSelectionMode::Exact)
                    .then(|| description.effective().into())
            }),
            effective_formulation: description.map(|description| description.effective().into()),
            authored_formulation_base64: match plan {
                ResolvedCommonPlan::Spatial(plan) => plan.authored_formulation_bytes().map(encode),
                ResolvedCommonPlan::Eigen(plan) => plan.authored_formulation_bytes().map(encode),
                ResolvedCommonPlan::Algebraic(plan) => {
                    plan.authored_formulation_bytes().map(encode)
                }
                _ => None,
            },
            scaling: scaling_request(plan),
            solve: solve_request(plan),
            spectral: plan
                .as_eigen()
                .map(|plan| WireEigenRequest::from_native(plan.request())),
            temporal: temporal_request(plan),
            time_backend: WireTimeBackend::from_plan(plan),
            enforcement: plan
                .as_algebraic()
                .and_then(|plan| plan.enforcement())
                .map(WireEnforcement::from_native),
            residual_scales: plan
                .as_algebraic()
                .filter(|plan| plan.nonlinear().is_some())
                .map(|plan| {
                    plan.residual_scales()
                        .iter()
                        .map(WireResidualScale::from_native)
                        .collect()
                }),
            backend: plan.solver_backend().to_owned(),
            backend_version: plan.solver_backend_version().to_owned(),
            realization_base64: graph,
        })
    }

    fn validate_header(&self) -> Result<(), Diagnostic> {
        if self.schema != SCHEMA || self.encoding != ENCODING {
            return Err(invalid(
                "resolved common Plan has an unknown schema or encoding",
            ));
        }
        if self.family != WirePlanFamily::Algebraic
            && (self.enforcement.is_some() || self.residual_scales.is_some())
        {
            return Err(invalid(
                "finite enforcement or residual scales cannot accompany a spatial or temporal Plan",
            ));
        }
        if matches!(self.temporal, Some(WireTemporal::Ode { .. })) != self.time_backend.is_some() {
            return Err(invalid(
                "controlled temporal policy and time backend must be present together",
            ));
        }
        let time = self.family == WirePlanFamily::Time;
        if self.family == WirePlanFamily::Eigen {
            if self.spectral.is_none()
                || self.solve.is_some()
                || self.mesh_base64.is_some()
                || self.spatial.is_some()
                || self.realization_base64.is_some()
                || self.temporal.is_some()
                || self.scaling.is_some()
                || self.requested_formulation.is_some()
                || self.effective_formulation != Some(WireFormulation::FiniteHermitianPencil)
            {
                return Err(invalid(
                    "spectral Plan has incompatible controls or replay roots",
                ));
            }
            return Ok(());
        }
        if self.spectral.is_some() {
            return Err(invalid("spectral controls crossed another Plan family"));
        }
        if self.family == WirePlanFamily::Algebraic {
            if self.mesh_base64.is_some()
                || self.spatial.is_some()
                || self.realization_base64.is_some()
                || self.temporal.is_some()
                || self.scaling.is_some()
                || self.requested_formulation.is_some()
                || !matches!(
                    self.effective_formulation,
                    None | Some(WireFormulation::HarmonicResponse)
                )
                || self.solve.is_none()
            {
                return Err(invalid(
                    "finite Plan has incompatible spatial or temporal roots",
                ));
            }
            return Ok(());
        }
        if time
            != (self.mesh_base64.is_none()
                && self.spatial.is_none()
                && self.realization_base64.is_none())
        {
            return Err(invalid(
                "resolved common Plan has an incoherent ODE/spatial root shape",
            ));
        }
        let compatible_temporal = matches!(
            (&self.family, &self.temporal),
            (
                WirePlanFamily::Time,
                Some(WireTemporal::Ode { .. } | WireTemporal::Process { .. })
            ) | (
                WirePlanFamily::Spatial,
                None | Some(WireTemporal::BackwardEuler { .. } | WireTemporal::Ode { .. })
            ) | (
                WirePlanFamily::TransientFlow,
                Some(WireTemporal::BackwardEuler { .. })
            ) | (WirePlanFamily::SteadyStokes, None)
        );
        if !compatible_temporal {
            return Err(invalid(
                "resolved common Plan has an incompatible temporal policy",
            ));
        }
        if self.requested_formulation.is_some() && self.effective_formulation.is_none() {
            return Err(invalid(
                "resolved common Plan requests a Formulation without an effective Formulation",
            ));
        }
        if self.authored_formulation_base64.is_some()
            && (!matches!(self.family, WirePlanFamily::Spatial)
                || self.requested_formulation.is_some()
                || !matches!(
                    self.effective_formulation,
                    Some(
                        WireFormulation::PrimalGalerkin
                            | WireFormulation::IntegralConservative
                            | WireFormulation::HarmonicResponse
                    )
                ))
        {
            return Err(invalid(
                "authored Formulation payload requires one admitted authored primal or scalar interval Plan",
            ));
        }
        Ok(())
    }

    fn resolve(
        &self,
        linear_backend: &dyn LinearSolverBackend,
        time_backend: &[TimeBackendCapabilities],
    ) -> Result<ResolvedCommonPlan, Diagnostic> {
        let admitted_time_backend = match (&self.temporal, &self.time_backend) {
            (Some(WireTemporal::Ode { method, .. }), Some(backend)) => {
                Some(backend.resolve(*method, time_backend)?)
            }
            _ => None,
        };
        let model_bytes = decode(&self.model_base64, "Model")?;
        let model = ModelEnvelope::from_json(&model_bytes, ModelDecoderLimits::default())?;
        if self.family == WirePlanFamily::Eigen {
            let request = self
                .spectral
                .as_ref()
                .ok_or_else(|| invalid("spectral controls are absent"))?
                .to_native()?;
            let authored = self
                .authored_formulation_base64
                .as_ref()
                .map(|value| {
                    decode(value, "finite weak Formulation").and_then(|bytes| {
                        eqiora_compiler::AuthoredFormulationProjection::decode(&bytes)
                    })
                })
                .transpose()?;
            return CommonEigenPlan::resolve(&model, request, linear_backend, authored.as_ref())
                .map(|plan| ResolvedCommonPlan::Eigen(Box::new(plan)));
        }
        if self.family == WirePlanFamily::Algebraic {
            let Some(request) = self
                .solve
                .as_ref()
                .map(|solve| solve.to_native(linear_backend))
                .transpose()?
            else {
                return Err(invalid("finite Plan requires solve controls"));
            };
            return CommonAlgebraicPlan::resolve(
                &model,
                request,
                self.enforcement
                    .as_ref()
                    .map(WireEnforcement::to_native)
                    .transpose()?,
                &self
                    .residual_scales
                    .as_deref()
                    .unwrap_or_default()
                    .iter()
                    .map(WireResidualScale::to_native)
                    .collect::<Result<Vec<_>, _>>()?,
                self.authored_formulation_base64
                    .as_ref()
                    .map(|encoded| {
                        eqiora_compiler::AuthoredFormulationProjection::decode(&decode(
                            encoded,
                            "finite authored Formulation",
                        )?)
                    })
                    .transpose()?
                    .as_ref(),
                linear_backend,
            )
            .map(|plan| ResolvedCommonPlan::Algebraic(Box::new(plan)));
        }
        if self.family == WirePlanFamily::Time {
            if let Some(WireTemporal::Process { method }) = &self.temporal {
                if self.solve.is_some() {
                    return Err(invalid("process Plan does not consume a solve policy"));
                }
                let kernel = model.to_program().map_err(|diagnostics| {
                    diagnostics
                        .into_iter()
                        .next()
                        .expect("Model replay diagnostic")
                })?;
                return crate::CommonTimePlan::resolve_process(&model, &kernel, *method)
                    .map(|plan| ResolvedCommonPlan::Time(Box::new(plan)));
            }
            let temporal = self
                .temporal
                .as_ref()
                .ok_or_else(|| invalid("ODE Plan omitted its method policy"))?
                .to_native()?;
            let Some(temporal) = temporal.as_ode().cloned() else {
                return Err(invalid(
                    "ODE Plan requires a controlled continuous time policy",
                ));
            };
            let program = model.to_program().map_err(|diagnostics| {
                invalid(format!(
                    "persisted ODE Model did not replay: {}",
                    diagnostics
                        .iter()
                        .map(eqiora_core::Diagnostic::message)
                        .collect::<Vec<_>>()
                        .join("; ")
                ))
            })?;
            let backend = admitted_time_backend
                .ok_or_else(|| invalid("ODE Plan omitted its time backend"))?;
            return ResolvedCommonPlan::resolve_ode(
                &model,
                &program,
                temporal,
                backend,
                self.solve
                    .as_ref()
                    .map(|solve| solve.to_native(linear_backend))
                    .transpose()?,
                linear_backend,
            );
        }

        let mesh = self
            .mesh_base64
            .as_deref()
            .ok_or_else(|| invalid("spatial Plan omitted its authenticated Mesh"))?;
        let mesh = AuthenticatedCommonMesh::from_bytes(&decode(mesh, "Mesh")?)?;
        let spatial = self
            .spatial
            .as_ref()
            .ok_or_else(|| invalid("spatial Plan omitted its spatial request"))?
            .to_native(&model)?;
        let method = match self.requested_formulation {
            Some(formulation) => match spatial {
                CommonMethodRequest::Uniform(spatial) => CommonMethodRequest::Exact {
                    spatial,
                    formulation: formulation.into(),
                },
                CommonMethodRequest::Scoped(_) | CommonMethodRequest::Exact { .. } => {
                    return Err(invalid(
                        "exact Formulation request cannot accompany scoped spatial policies",
                    ));
                }
            },
            None => spatial,
        };
        let solve = self
            .solve
            .as_ref()
            .ok_or_else(|| invalid("spatial Plan omitted its solve request"))?
            .to_native(linear_backend)?;
        let scaling = if matches!(self.family, WirePlanFamily::Spatial) {
            if self.scaling.is_some() {
                return Err(invalid("linear Plan carries incompressible scaling"));
            }
            let graph_bytes = decode(
                self.realization_base64
                    .as_deref()
                    .ok_or_else(|| invalid("linear Plan omitted its realization"))?,
                "realization",
            )?;
            let graph = PortableRealizationGraph::from_bytes(&graph_bytes)?;
            let [system] = graph.systems() else {
                return Err(invalid("linear Plan requires one realized system"));
            };
            match system.scaling() {
                eqiora_realization::SystemScaling::Dimensional => None,
                eqiora_realization::SystemScaling::SymmetricCongruence(scales) => {
                    Some(CommonScalingRequest::SymmetricCongruence(scales.clone()))
                }
            }
        } else {
            self.scaling
                .as_ref()
                .map(WireScalingRequest::to_native)
                .transpose()?
                .flatten()
                .map(CommonScalingRequest::Incompressible)
        };
        let temporal = self
            .temporal
            .as_ref()
            .map(WireTemporal::to_native)
            .transpose()?;
        let authored_formulation = self
            .authored_formulation_base64
            .as_deref()
            .map(|value| decode(value, "authored Formulation"))
            .transpose()?
            .map(|bytes| AuthoredFormulationProjection::decode(&bytes))
            .transpose()?;
        ResolvedCommonPlan::resolve(
            &model,
            mesh,
            method,
            solve,
            scaling,
            temporal,
            linear_backend,
            admitted_time_backend,
            authored_formulation.as_ref(),
        )
    }
}

impl WireSpatialRequest {
    fn to_native(&self, model: &ModelEnvelope) -> Result<CommonMethodRequest, Diagnostic> {
        match self {
            Self::Uniform { policy } => Ok(CommonMethodRequest::Uniform((*policy).into())),
            Self::Scoped { bindings } => {
                if bindings.is_empty() {
                    return Err(invalid("scoped spatial request cannot be empty"));
                }
                let model = model.digest()?;
                bindings
                    .iter()
                    .map(|binding| {
                        Ok(CommonScopedSpatialPolicy::new(
                            model.clone(),
                            parse_id::<kinds::Domain>(&binding.domain_ulid, "Domain")?,
                            binding.policy.into(),
                        ))
                    })
                    .collect::<Result<Vec<_>, Diagnostic>>()
                    .map(CommonMethodRequest::Scoped)
            }
        }
    }
}

impl WireSolve {
    fn to_native(
        &self,
        backend: &dyn LinearSolverBackend,
    ) -> Result<CommonSolvePolicy, Diagnostic> {
        match self {
            Self::Linear { linear } => linear.to_native(backend).map(CommonSolvePolicy::Linear),
            Self::Newton { linear, nonlinear } => Ok(CommonSolvePolicy::Newton {
                linear: linear.to_native(backend)?,
                nonlinear: NonlinearSolvePlan::new(
                    nonlinear.relative_tolerance,
                    nonlinear.absolute_tolerance,
                    nonzero(nonlinear.maximum_iterations, "nonlinear maximum_iterations")?,
                    nonlinear.maximum_line_search_steps,
                )?,
            }),
        }
    }
}

impl From<CommonSpatialPolicy> for WireSpatialPolicy {
    fn from(value: CommonSpatialPolicy) -> Self {
        match value {
            CommonSpatialPolicy::TetrahedralEdge => Self::TetrahedralEdge,
            CommonSpatialPolicy::TetrahedralFace => Self::TetrahedralFace,
            CommonSpatialPolicy::Q1 => Self::Q1,
            CommonSpatialPolicy::P1 => Self::P1,
            CommonSpatialPolicy::CellCenteredTpfa => Self::CellCenteredTpfa,
            CommonSpatialPolicy::MiniP1 => Self::MiniP1,
            CommonSpatialPolicy::CellCentered => Self::CellCentered,
        }
    }
}

impl From<WireSpatialPolicy> for CommonSpatialPolicy {
    fn from(value: WireSpatialPolicy) -> Self {
        match value {
            WireSpatialPolicy::TetrahedralEdge => Self::TetrahedralEdge,
            WireSpatialPolicy::TetrahedralFace => Self::TetrahedralFace,
            WireSpatialPolicy::Q1 => Self::Q1,
            WireSpatialPolicy::P1 => Self::P1,
            WireSpatialPolicy::CellCenteredTpfa => Self::CellCenteredTpfa,
            WireSpatialPolicy::MiniP1 => Self::MiniP1,
            WireSpatialPolicy::CellCentered => Self::CellCentered,
        }
    }
}

impl From<FormulationKind> for WireFormulation {
    fn from(value: FormulationKind) -> Self {
        match value {
            FormulationKind::FiniteHermitianPencil => Self::FiniteHermitianPencil,
            FormulationKind::FirstOrderEvolution => Self::FirstOrderEvolution,
            FormulationKind::HarmonicResponse => Self::HarmonicResponse,
            FormulationKind::PrimalGalerkin => Self::PrimalGalerkin,
            FormulationKind::MixedGalerkin => Self::MixedGalerkin,
            FormulationKind::IntegralConservative => Self::IntegralConservative,
        }
    }
}

impl From<WireFormulation> for FormulationKind {
    fn from(value: WireFormulation) -> Self {
        match value {
            WireFormulation::FiniteHermitianPencil => Self::FiniteHermitianPencil,
            WireFormulation::FirstOrderEvolution => Self::FirstOrderEvolution,
            WireFormulation::HarmonicResponse => Self::HarmonicResponse,
            WireFormulation::PrimalGalerkin => Self::PrimalGalerkin,
            WireFormulation::MixedGalerkin => Self::MixedGalerkin,
            WireFormulation::IntegralConservative => Self::IntegralConservative,
        }
    }
}

fn family(plan: &ResolvedCommonPlan) -> WirePlanFamily {
    match plan {
        ResolvedCommonPlan::Eigen(_) => WirePlanFamily::Eigen,
        ResolvedCommonPlan::Algebraic(_) => WirePlanFamily::Algebraic,
        ResolvedCommonPlan::Time(_) => WirePlanFamily::Time,
        ResolvedCommonPlan::Spatial(_) => WirePlanFamily::Spatial,
        ResolvedCommonPlan::SteadyStokes(_) => WirePlanFamily::SteadyStokes,
        ResolvedCommonPlan::TransientFlow(_) => WirePlanFamily::TransientFlow,
    }
}

fn plan_model_artifact(plan: &ResolvedCommonPlan) -> &ModelEnvelope {
    match plan {
        ResolvedCommonPlan::Eigen(plan) => plan.model_artifact(),
        ResolvedCommonPlan::Algebraic(plan) => plan.model_artifact(),
        ResolvedCommonPlan::Time(plan) => plan.model_artifact(),
        ResolvedCommonPlan::Spatial(plan) => plan.admission.model(),
        ResolvedCommonPlan::SteadyStokes(plan) => plan.admission.model(),
        ResolvedCommonPlan::TransientFlow(plan) => plan.admission.model(),
    }
}

fn plan_authenticated_mesh(plan: &ResolvedCommonPlan) -> Option<AuthenticatedCommonMesh> {
    let admission = match plan {
        ResolvedCommonPlan::Eigen(_)
        | ResolvedCommonPlan::Algebraic(_)
        | ResolvedCommonPlan::Time(_) => return None,
        ResolvedCommonPlan::Spatial(plan) => &plan.admission,
        ResolvedCommonPlan::SteadyStokes(plan) => &plan.admission,
        ResolvedCommonPlan::TransientFlow(plan) => &plan.admission,
    };
    Some(admission.authenticated_mesh())
}

impl CommonSpatialPlan {
    pub(crate) fn authenticated_mesh(&self) -> AuthenticatedCommonMesh {
        self.admission.authenticated_mesh()
    }
}

fn portable_graph(plan: &ResolvedCommonPlan) -> Option<&PortableRealizationGraph> {
    match plan {
        ResolvedCommonPlan::Eigen(_)
        | ResolvedCommonPlan::Algebraic(_)
        | ResolvedCommonPlan::Time(_) => None,
        ResolvedCommonPlan::Spatial(plan) => Some(plan.portable_realization()),
        ResolvedCommonPlan::SteadyStokes(plan) => Some(plan.portable_realization()),
        ResolvedCommonPlan::TransientFlow(plan) => Some(plan.portable_realization()),
    }
}

fn spatial_request(plan: &ResolvedCommonPlan) -> Option<WireSpatialRequest> {
    let uniform = |policy| WireSpatialRequest::Uniform { policy };
    match plan {
        ResolvedCommonPlan::Eigen(_)
        | ResolvedCommonPlan::Algebraic(_)
        | ResolvedCommonPlan::Time(_) => None,
        ResolvedCommonPlan::Spatial(plan) => Some(match plan.spatial_request() {
            CommonSpatialRequest::Uniform(policy) => uniform(policy.into()),
            CommonSpatialRequest::Scoped(bindings) => WireSpatialRequest::Scoped {
                bindings: bindings
                    .into_iter()
                    .map(|binding| WireScopedSpatialPolicy {
                        domain_ulid: binding.domain().ulid().to_string(),
                        policy: binding.policy().into(),
                    })
                    .collect(),
            },
        }),
        ResolvedCommonPlan::SteadyStokes(_) => Some(uniform(WireSpatialPolicy::MiniP1)),
        ResolvedCommonPlan::TransientFlow(plan) => Some(uniform(match plan.admission.spatial {
            NativeSpatialPolicy::TransientMiniP1(_) => WireSpatialPolicy::MiniP1,
            NativeSpatialPolicy::TransientCellCentered(_) => WireSpatialPolicy::CellCentered,
            _ => unreachable!("transient Plan retains a transient spatial policy"),
        })),
    }
}

fn solve_request(plan: &ResolvedCommonPlan) -> Option<WireSolve> {
    plan.canonical_solve_request().map(wire_solve)
}

fn nonzero(value: usize, label: &str) -> Result<NonZeroUsize, Diagnostic> {
    NonZeroUsize::new(value).ok_or_else(|| invalid(format!("{label} must be positive")))
}

fn parse_id<K: Entity>(value: &str, label: &str) -> Result<Id<K>, Diagnostic> {
    Ulid::from_string(value).map(Id::from_ulid).map_err(|_| {
        invalid(format!(
            "resolved common Plan contains an invalid {label} ULID"
        ))
    })
}

fn encode(bytes: &[u8]) -> String {
    BASE64_STANDARD.encode(bytes)
}

fn decode(value: &str, label: &str) -> Result<Vec<u8>, Diagnostic> {
    let bytes = BASE64_STANDARD
        .decode(value)
        .map_err(|error| invalid(format!("invalid canonical base64 {label}: {error}")))?;
    if encode(&bytes) != value {
        return Err(invalid(format!("{label} is not canonical padded base64")));
    }
    Ok(bytes)
}

pub(super) fn finite_enforcement_bytes(
    enforcement: Option<&crate::finite_constraints::FiniteConstraintEnforcement>,
) -> Result<Vec<u8>, Diagnostic> {
    serde_json::to_vec(&enforcement.map(WireEnforcement::from_native))
        .map_err(|error| invalid(format!("cannot encode finite enforcement intent: {error}")))
}

pub(super) fn temporal_policy_bytes(policy: &CommonTemporalPolicy) -> Result<Vec<u8>, Diagnostic> {
    serde_json::to_vec(&WireTemporal::from_policy(policy))
        .map_err(|error| invalid(format!("cannot encode temporal policy: {error}")))
}
