//! Shared inspection of the one native common Plan sum.

use eqiora_solver::{
    ExecutionProvider, LinearOperatorProperties, SolverPlan, SolverPlanningObjective,
    SolverProvider,
};

use super::{
    CommonOdePlan, CommonSpatialPlan, CommonSteadyStokesPlan, CommonTransientFlowPlan,
    ResolvedCommonPlan,
};

impl ResolvedCommonPlan {
    /// Borrow the finite-time Plan independently of its admitted method.
    #[must_use]
    pub fn as_time(&self) -> Option<&crate::CommonTimePlan> {
        match self {
            Self::Time(plan) => Some(plan),
            _ => None,
        }
    }
    /// Borrow the admitted Hermitian spectral Plan.
    #[must_use]
    pub fn as_eigen(&self) -> Option<&super::CommonEigenPlan> {
        match self {
            Self::Eigen(plan) => Some(plan),
            _ => None,
        }
    }
    #[must_use]
    pub fn as_algebraic(&self) -> Option<&super::CommonAlgebraicPlan> {
        match self {
            Self::Algebraic(plan) => Some(plan),
            _ => None,
        }
    }
    /// Exact identity of this complete resolved Plan.
    #[must_use]
    pub fn identity(&self) -> &str {
        match self {
            Self::Eigen(plan) => plan.identity(),
            Self::Algebraic(plan) => plan.identity(),
            Self::Time(plan) => plan.identity(),
            Self::Spatial(plan) => plan.identity(),
            Self::SteadyStokes(plan) => plan.identity(),
            Self::TransientFlow(plan) => plan.identity(),
        }
    }

    /// Exact semantic Model identifier.
    #[must_use]
    pub fn model_id(&self) -> &str {
        match self {
            Self::Eigen(plan) => plan.model_id(),
            Self::Algebraic(plan) => plan.model_id(),
            Self::Time(plan) => plan.model_id(),
            Self::Spatial(plan) => plan.model_id(),
            Self::SteadyStokes(plan) => plan.model_id(),
            Self::TransientFlow(plan) => plan.model_id(),
        }
    }

    /// Exact canonical Model artifact digest.
    #[must_use]
    pub fn model_digest(&self) -> &str {
        match self {
            Self::Eigen(plan) => plan.model_digest(),
            Self::Algebraic(plan) => plan.model_digest(),
            Self::Time(plan) => plan.model_digest(),
            Self::Spatial(plan) => plan.model_digest(),
            Self::SteadyStokes(plan) => plan.model_digest(),
            Self::TransientFlow(plan) => plan.model_digest(),
        }
    }

    /// Exact authored Model revision.
    #[must_use]
    pub const fn model_revision(&self) -> u64 {
        match self {
            Self::Eigen(plan) => plan.model_revision(),
            Self::Algebraic(plan) => plan.model_revision(),
            Self::Time(plan) => plan.model_revision(),
            Self::Spatial(plan) => plan.model_revision(),
            Self::SteadyStokes(plan) => plan.model_revision(),
            Self::TransientFlow(plan) => plan.model_revision(),
        }
    }

    /// Exact physical Geometry digest, absent for coordinate-factor spatial Plans.
    #[must_use]
    pub fn geometry_digest(&self) -> Option<&str> {
        match self {
            Self::Eigen(_) | Self::Algebraic(_) | Self::Time(_) => None,
            Self::Spatial(plan) => plan.geometry_digest(),
            Self::SteadyStokes(plan) => Some(plan.geometry_digest()),
            Self::TransientFlow(plan) => Some(plan.geometry_digest()),
        }
    }

    /// Exact Mesh digest for a spatial Plan.
    #[must_use]
    pub fn mesh_digest(&self) -> Option<&str> {
        match self {
            Self::Eigen(_) | Self::Algebraic(_) | Self::Time(_) => None,
            Self::Spatial(plan) => Some(plan.mesh_digest()),
            Self::SteadyStokes(plan) => Some(plan.mesh_digest()),
            Self::TransientFlow(plan) => Some(plan.mesh_digest()),
        }
    }

    /// Exact Geometry-to-Mesh correspondence digest for a spatial Plan.
    #[must_use]
    pub fn correspondence_digest(&self) -> Option<&str> {
        match self {
            Self::Eigen(_) | Self::Algebraic(_) | Self::Time(_) => None,
            Self::Spatial(plan) => plan.correspondence_digest(),
            Self::SteadyStokes(plan) => Some(plan.correspondence_digest()),
            Self::TransientFlow(plan) => Some(plan.correspondence_digest()),
        }
    }

    /// Exact Mesh production occurrence digest for a spatial Plan.
    #[must_use]
    pub fn production_digest(&self) -> Option<&str> {
        match self {
            Self::Eigen(_) | Self::Algebraic(_) | Self::Time(_) => None,
            Self::Spatial(plan) => plan.production_digest(),
            Self::SteadyStokes(plan) => Some(plan.production_digest()),
            Self::TransientFlow(plan) => Some(plan.production_digest()),
        }
    }

    /// Exact portable realization-graph digest for a spatial Plan.
    #[must_use]
    pub fn realization_digest(&self) -> Option<&str> {
        match self {
            Self::Eigen(_) | Self::Algebraic(_) | Self::Time(_) => None,
            Self::Spatial(plan) => Some(plan.realization_digest()),
            Self::SteadyStokes(plan) => Some(plan.realization_digest()),
            Self::TransientFlow(plan) => Some(plan.realization_digest()),
        }
    }

    /// Effective linear solve, including implicit finite-time stages.
    #[must_use]
    pub fn effective_solver(&self) -> Option<&SolverPlan> {
        match self {
            Self::Algebraic(plan) => Some(plan.linear()),
            Self::Eigen(_) => None,
            Self::Time(plan) => plan.as_ode()?.linear.as_ref().map(|linear| &linear.solver),
            Self::Spatial(plan) => Some(plan.linear()),
            Self::SteadyStokes(plan) => Some(plan.linear()),
            Self::TransientFlow(plan) => Some(plan.linear()),
        }
    }

    /// Exact linear solver release, including its declared library inventory.
    #[must_use]
    pub fn linear_solver_provider(&self) -> Option<SolverProvider> {
        match self {
            Self::Algebraic(plan) => Some(plan.solver_provider()),
            Self::Eigen(_) => None,
            Self::Time(plan) => plan.linear_solver_provider(),
            Self::Spatial(plan) => Some(plan.admission.linear.provider),
            Self::SteadyStokes(plan) => Some(plan.admission.linear.provider),
            Self::TransientFlow(plan) => Some(plan.admission.linear.provider),
        }
    }

    /// Exact execution provider release and host worker count selected for linear solves.
    #[must_use]
    pub fn linear_execution_provider(&self) -> Option<(ExecutionProvider, usize)> {
        match self {
            Self::Algebraic(plan) => Some((plan.linear.execution, plan.linear.workers.get())),
            Self::Eigen(_) => None,
            Self::Time(plan) => plan
                .as_ode()?
                .linear
                .as_ref()
                .map(|linear| (linear.execution, linear.workers.get())),
            Self::Spatial(plan) => Some((
                plan.admission.linear.execution,
                plan.admission.linear.workers.get(),
            )),
            Self::SteadyStokes(plan) => Some((
                plan.admission.linear.execution,
                plan.admission.linear.workers.get(),
            )),
            Self::TransientFlow(plan) => Some((
                plan.admission.linear.execution,
                plan.admission.linear.workers.get(),
            )),
        }
    }

    /// Linear operator class owned by the resolved capability.
    #[must_use]
    pub fn operator_properties(&self) -> Option<LinearOperatorProperties> {
        match self {
            Self::Algebraic(_) => Some(LinearOperatorProperties::General),
            Self::Eigen(_) => None,
            Self::Time(plan) => plan
                .as_ode()?
                .linear
                .as_ref()
                .map(|_| LinearOperatorProperties::General),
            Self::Spatial(plan) => Some(plan.admission.operator_properties),
            Self::SteadyStokes(_) => Some(LinearOperatorProperties::SymmetricIndefinite),
            Self::TransientFlow(_) => Some(LinearOperatorProperties::General),
        }
    }

    /// Effective solver/time backend identity.
    #[must_use]
    pub fn solver_backend(&self) -> &'static str {
        match self {
            Self::Eigen(plan) => plan.solver_provider().id().as_str(),
            Self::Algebraic(plan) => plan.solver_provider().id().as_str(),
            Self::Time(plan) => plan.backend().id(),
            Self::Spatial(plan) => plan.admission.linear.provider.id().as_str(),
            Self::SteadyStokes(plan) => plan.admission.linear.provider.id().as_str(),
            Self::TransientFlow(plan) => plan.solver_provider().id().as_str(),
        }
    }

    /// Effective solver/time backend implementation version.
    #[must_use]
    pub fn solver_backend_version(&self) -> &'static str {
        match self {
            Self::Eigen(plan) => plan.solver_provider().implementation_version(),
            Self::Algebraic(plan) => plan.solver_provider().implementation_version(),
            Self::Time(plan) => plan.backend().version(),
            Self::Spatial(plan) => plan.admission.linear.provider.implementation_version(),
            Self::SteadyStokes(plan) => plan.admission.linear.provider.implementation_version(),
            Self::TransientFlow(plan) => plan.solver_provider().implementation_version(),
        }
    }

    pub(super) fn linear_policy(&self) -> Option<&super::NativeLinearPolicy> {
        match self {
            Self::Algebraic(plan) => Some(&plan.linear),
            Self::Eigen(_) => None,
            Self::Time(plan) => plan.as_ode()?.linear.as_ref(),
            Self::Spatial(plan) => Some(&plan.admission.linear),
            Self::SteadyStokes(plan) => Some(&plan.admission.linear),
            Self::TransientFlow(plan) => Some(&plan.admission.linear),
        }
    }

    /// Program-controlled solver-planning objective when one was requested.
    #[must_use]
    pub fn solver_planning_objective(&self) -> Option<SolverPlanningObjective> {
        match self.linear_policy() {
            Some(linear) => linear.planning_objective,
            None => None,
        }
    }

    /// Versioned solver-planning policy identity, when applicable.
    #[must_use]
    pub fn solver_planning_policy_id(&self) -> Option<&'static str> {
        match self.linear_policy() {
            Some(linear) => linear.planning_policy_id,
            None => None,
        }
    }

    /// Selected solver candidate identity, when planning was requested.
    #[must_use]
    pub fn selected_solver_candidate_id(&self) -> Option<&'static str> {
        match self.linear_policy() {
            Some(linear) => linear.selected_candidate_id,
            None => None,
        }
    }

    /// Evidence case attached to the selected solver candidate.
    #[must_use]
    pub fn selected_solver_evidence_case(&self) -> Option<&'static str> {
        match self.linear_policy() {
            Some(linear) => linear.selected_evidence_case,
            None => None,
        }
    }

    /// Stable reason codes for program-controlled solver planning.
    #[must_use]
    pub fn solver_planning_reasons(&self) -> &[(&'static str, &'static str)] {
        self.linear_policy()
            .map_or(&[], |linear| linear.planning_reasons.as_slice())
    }

    /// Decision-time typed solver size facts, absent when the owner did not establish them.
    #[must_use]
    pub fn solver_planning_size(&self) -> Option<eqiora_solver::SolverPlanningSize> {
        self.linear_policy()?.planning_profile.as_ref()?.size()
    }

    /// Effective decision-time forecast, distinct from the original caller request.
    #[must_use]
    pub fn solver_planning_cost_request(&self) -> Option<eqiora_solver::SolverCostRequest> {
        self.linear_policy()?
            .planning_profile
            .as_ref()?
            .cost_request()
    }

    /// Decision-time candidate work proxies and scoped numeric payload estimates.
    #[must_use]
    pub fn solver_planning_costs(&self) -> &[eqiora_solver::SolverCandidateCost] {
        self.linear_policy()
            .map_or(&[], |linear| linear.planning_costs.as_slice())
    }

    /// Borrow the ODE capability of a finite-time Plan, when admitted.
    #[must_use]
    pub fn as_ode(&self) -> Option<&CommonOdePlan> {
        match self {
            Self::Time(plan) => plan.as_ode(),
            _ => None,
        }
    }

    /// Borrow the exact linear spatial Plan when this is the linear variant.
    #[must_use]
    pub fn as_spatial(&self) -> Option<&CommonSpatialPlan> {
        match self {
            Self::Spatial(plan) => Some(plan),
            _ => None,
        }
    }

    /// Borrow the exact steady-Stokes Plan when this is that variant.
    #[must_use]
    pub fn as_steady_stokes(&self) -> Option<&CommonSteadyStokesPlan> {
        match self {
            Self::SteadyStokes(plan) => Some(plan),
            _ => None,
        }
    }

    /// Borrow the exact transient-flow Plan when this is that variant.
    #[must_use]
    pub fn as_transient_flow(&self) -> Option<&CommonTransientFlowPlan> {
        match self {
            Self::TransientFlow(plan) => Some(plan),
            _ => None,
        }
    }
}
