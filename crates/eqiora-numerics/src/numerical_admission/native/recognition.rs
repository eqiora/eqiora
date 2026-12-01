use super::*;

#[derive(Debug, Clone, PartialEq)]
pub(crate) enum ResourceDigests {
    Physical {
        geometry: String,
        mesh: String,
        correspondence: String,
        production: String,
    },
    Coordinates {
        source: String,
        mesh: String,
    },
}

impl ResourceDigests {
    pub(crate) fn geometry(&self) -> Option<&str> {
        match self {
            Self::Physical { geometry, .. } => Some(geometry),
            Self::Coordinates { .. } => None,
        }
    }
    pub(crate) fn mesh(&self) -> &str {
        match self {
            Self::Physical { mesh, .. } | Self::Coordinates { mesh, .. } => mesh,
        }
    }
    pub(crate) fn correspondence(&self) -> Option<&str> {
        match self {
            Self::Physical { correspondence, .. } => Some(correspondence),
            Self::Coordinates { .. } => None,
        }
    }
    pub(crate) fn production(&self) -> Option<&str> {
        match self {
            Self::Physical { production, .. } => Some(production),
            Self::Coordinates { .. } => None,
        }
    }
    pub(crate) fn bind(&self, bytes: &mut Vec<u8>) {
        match self {
            Self::Physical {
                geometry,
                mesh,
                correspondence,
                production,
            } => {
                for digest in [geometry, mesh, correspondence, production] {
                    push_framed(bytes, digest.as_bytes());
                }
            }
            Self::Coordinates { source, mesh } => {
                for value in ["coordinate-factors/v1", source, mesh] {
                    push_framed(bytes, value.as_bytes());
                }
            }
        }
    }
}

struct DigestedResources<'a> {
    geometry: &'a CanonicalGeometryV1,
    mesh: eqiora_artifact::ArtifactDigest,
    correspondence: eqiora_artifact::ArtifactDigest,
    production: eqiora_artifact::ArtifactDigest,
}

pub(crate) fn resource_digests(
    resources: &NativeMeshResources,
) -> Result<ResourceDigests, Diagnostic> {
    if let NativeMeshResources::Coordinates(grid) = resources {
        return Ok(ResourceDigests::Coordinates {
            source: grid.source.digest()?.to_string(),
            mesh: grid.mesh.digest()?.to_string(),
        });
    }
    let digests = digest_resources(resources)?;
    Ok(ResourceDigests::Physical {
        geometry: hex_bytes(&digests.geometry.digest_bytes()),
        mesh: digests.mesh.to_string(),
        correspondence: digests.correspondence.to_string(),
        production: digests.production.to_string(),
    })
}

fn digest_resources(resources: &NativeMeshResources) -> Result<DigestedResources<'_>, Diagnostic> {
    let (geometry, mesh, correspondence, production) = match resources {
        NativeMeshResources::Coordinates(_) => {
            return Err(invalid(
                "physical resource digests require Geometry-owned Mesh lineage",
            ));
        }
        NativeMeshResources::Cartesian {
            geometry,
            mesh,
            correspondence,
            production,
        } => (
            geometry,
            mesh.digest()?,
            correspondence.digest()?,
            production.digest()?,
        ),
        NativeMeshResources::AffineTriangleSimplicial {
            geometry,
            mesh,
            correspondence,
            production,
        }
        | NativeMeshResources::MshSimplicial {
            geometry,
            mesh,
            correspondence,
            production,
            ..
        } => (
            geometry,
            mesh.digest()?,
            correspondence.digest()?,
            production.digest()?,
        ),
    };
    Ok(DigestedResources {
        geometry,
        mesh,
        correspondence,
        production,
    })
}

pub(crate) fn resource_artifact_digests(
    resources: &NativeMeshResources,
) -> Result<
    (
        eqiora_artifact::ArtifactDigest,
        eqiora_artifact::ArtifactDigest,
        eqiora_artifact::ArtifactDigest,
        eqiora_artifact::ArtifactDigest,
    ),
    Diagnostic,
> {
    let digests = digest_resources(resources)?;
    Ok((
        eqiora_artifact::ArtifactDigest::from_sha256(digests.geometry.digest_bytes()),
        digests.mesh,
        digests.correspondence,
        digests.production,
    ))
}

pub(crate) fn select_exact_model(
    program: &KernelProgram,
    resources: &NativeMeshResources,
    request: &CommonSpatialRequest,
    scalar: Result<RecognizedNativeModel, Diagnostic>,
    transient: Result<TransientIncompressibleNavierStokesModel<2>, Diagnostic>,
    transient_geometry: Result<(), Diagnostic>,
) -> Result<RecognizedNativeModel, Diagnostic> {
    // A shared weak form and a cell-integrated form can describe the same
    // equations. Select their numerical projection from the explicit method;
    // multiple implementations do not make the mathematical Model ambiguous.
    let cell_centered =
        *request == CommonSpatialRequest::Uniform(CommonSpatialPolicy::CellCentered);
    let mini_pair = *request == CommonSpatialRequest::Uniform(CommonSpatialPolicy::MiniP1);
    if scalar.is_ok() && !cell_centered && !mini_pair {
        return scalar;
    }
    let stokes = recognize_steady_incompressible_stokes_geometry_mathematics(program);
    // The shared projection currently has no mixed pressure-gauge row. Retain
    // the exact constrained projection when its mathematical owner requires
    // that row; open mixed systems keep their existing shared projection.
    let constrained_mixed = mini_pair
        && stokes
            .as_ref()
            .ok()
            .and_then(|model| {
                crate::canonical_stokes::steady_stokes_algebraic_structure(model).ok()
            })
            .is_some_and(|structure| !structure.constraints().is_empty());
    if scalar.is_ok() && !cell_centered && !constrained_mixed {
        return scalar;
    }
    if stokes.is_ok() && (transient.is_ok() || transient_geometry.is_ok()) {
        return Err(invalid(
            "Model has incompatible steady and transient mathematical projections",
        ));
    }
    if stokes.is_ok() {
        let (NativeMeshResources::MshSimplicial {
            geometry,
            mesh,
            correspondence,
            ..
        }
        | NativeMeshResources::AffineTriangleSimplicial {
            geometry,
            mesh,
            correspondence,
            ..
        }) = resources
        else {
            return Err(invalid(
                "steady incompressible mixed form requires authenticated affine-triangle resources",
            ));
        };
        return SteadyStokesGeometryBinding2d::new_authenticated(
            program,
            geometry,
            mesh,
            correspondence,
        )
        .map(Box::new)
        .map(RecognizedNativeModel::Stokes);
    }
    if transient.is_ok() || transient_geometry.is_ok() {
        if let NativeMeshResources::MshSimplicial {
            geometry,
            mesh,
            correspondence,
            ..
        } = resources
        {
            return TransientNavierStokesGeometryBinding2d::new_authenticated(
                program,
                geometry,
                mesh,
                correspondence,
            )
            .map(Box::new)
            .map(RecognizedNativeModel::TransientGeometry);
        }
        let transient = transient?;
        let exact_bounds = resources
            .geometry()?
            .planar_rectangle_bounds()
            .ok_or_else(|| {
                invalid("transient storage realization requires an exact planar rectangle Geometry")
            })?;
        if !exact_bounds
            .iter()
            .zip(transient.bounds())
            .all(|(caller, model)| {
                caller[0].to_bits() == model[0].to_bits()
                    && caller[1].to_bits() == model[1].to_bits()
            })
        {
            return Err(invalid(
                "caller Mesh Geometry bounds differ from Model-owned transient Domain",
            ));
        }
        return Ok(RecognizedNativeModel::Transient(Box::new(transient)));
    }
    let scalar = scalar.err().unwrap_or_else(|| {
        invalid("the shared weak form does not realize the requested cell-centered method")
    });
    let stokes = stokes.unwrap_err();
    let transient_message = match (&transient, &transient_geometry) {
        (Err(cartesian), Err(geometry)) => format!(
            "Cartesian [{}: {}]; Geometry [{}: {}]",
            cartesian.code(),
            cartesian.message(),
            geometry.code(),
            geometry.message()
        ),
        _ => unreachable!("recognized transient handled above"),
    };
    Err(invalid(format!(
        "Model has no admitted exact mathematical realization: scalar conservation form [{}: {}]; steady incompressible mixed form [{}: {}]; transient storage form [{transient_message}]",
        scalar.code(),
        scalar.message(),
        stokes.code(),
        stokes.message(),
    )))
}

pub(crate) fn lower_scalar_candidate(
    program: &KernelProgram,
    resources: &NativeMeshResources,
    initial_time_s: Option<f64>,
    equation_tests: &BTreeMap<eqiora_core::RawId, eqiora_core::RawId>,
) -> Result<RecognizedNativeModel, Diagnostic> {
    match lower_scalar_typed::<f64>(program, resources, initial_time_s, equation_tests) {
        Ok(equations) => Ok(RecognizedNativeModel::Spatial(Box::new(equations))),
        Err(real) => {
            let complex = lower_scalar_typed::<num_complex::Complex64>(
                program,
                resources,
                initial_time_s,
                equation_tests,
            )
            .map_err(|complex| {
                invalid(format!(
                    "scalar real admission [{}]; complex admission [{}]",
                    real.message(),
                    complex.message()
                ))
            })?;
            Ok(RecognizedNativeModel::ComplexSpatial(Box::new(complex)))
        }
    }
}

fn lower_scalar_typed<S: crate::spatial_expression::Coefficient>(
    program: &KernelProgram,
    resources: &NativeMeshResources,
    initial_time_s: Option<f64>,
    equation_tests: &BTreeMap<eqiora_core::RawId, eqiora_core::RawId>,
) -> Result<ExecutableSpatialEquations<S>, Diagnostic> {
    if matches!(
        resources,
        NativeMeshResources::AffineTriangleSimplicial { .. }
    ) || resources.geometry()?.polyhedral_vertices().is_some()
        || matches!(resources, NativeMeshResources::MshSimplicial { geometry, policy, .. } if geometry.region().is_some() || (matches!(policy, MshSourcePolicy::External(_)) && geometry.planar_rectangle_bounds().is_some()))
    {
        return ExecutableSpatialEquations::simplicial(
            program,
            resources,
            initial_time_s,
            equation_tests,
        );
    }
    let NativeMeshResources::Cartesian {
        geometry,
        mesh,
        correspondence,
        ..
    } = resources
    else {
        return Err(invalid(
            "scalar elliptic lowering requires authenticated Cartesian resources",
        ));
    };
    let source_domains = program
        .nodes()
        .filter(|node| {
            matches!(node,
        eqiora_schema::kernel::KernelNode::Domain(domain)
            if matches!(domain.kind(), eqiora_schema::kernel::DomainKind::CartesianBox { .. }))
        })
        .count();
    if source_domains > 0 {
        return ExecutableSpatialEquations::source_regions(
            program,
            mesh.mesh(),
            initial_time_s,
            equation_tests,
        );
    }
    let (domain, bounds, boundaries) =
        geometry_cartesian_support(program, geometry, mesh, correspondence)?;
    ExecutableSpatialEquations::new(
        program,
        domain,
        bounds,
        boundaries,
        initial_time_s,
        equation_tests,
    )
}

impl RecognizedNativeAdmission {
    /// The original canonical real CSR and its step sensitivities support the
    /// same host executor. Region assembly keeps its own reference provenance.
    pub(super) fn supports_threaded_transient_q1(
        &self,
        spatial: &NativeSpatialPolicy,
        discretizations: &[eqiora_realization::DomainFieldDiscretization],
        temporal: Option<&CommonTemporalPolicy>,
        nonlinear: Option<NonlinearSolvePlan>,
    ) -> bool {
        let (
            RecognizedNativeModel::Spatial(equations),
            NativeMeshResources::Cartesian { .. },
            NativeSpatialPolicy::FiniteElement(_),
        ) = (&self.recognized, &self.resources, spatial)
        else {
            return false;
        };
        let [region] = equations.regions.as_slice() else {
            return false;
        };
        let form = &region.form;
        let [(_, field)] = form.fields() else {
            return false;
        };
        field.scalar_domain() == eqiora_core::ScalarDomain::Real
            && field.shape().is_scalar()
            && equations.interfaces.is_empty()
            && form.dimension() == 2
            && form.motion().is_none()
            && form.kinematics().is_empty()
            && !form.is_nonlinear()
            && form.is_transient()
            && nonlinear.is_none()
            && temporal
                .and_then(CommonTemporalPolicy::as_backward_euler)
                .is_some()
            && discretizations
                .iter()
                .flat_map(|d| d.field_spaces())
                .all(|f| f.space() == Space::continuous_lagrange(std::num::NonZeroU16::MIN))
    }
}

pub(crate) fn require_policy_compatibility(
    properties: LinearOperatorProperties,
    linear: &NativeLinearPolicy,
    scalar_domain: eqiora_core::ScalarDomain,
    parallel_host: bool,
) -> Result<(), Diagnostic> {
    // Solver planning has already authenticated the requested provider release,
    // library inventory, host topology and worker count against the live backend.
    let placement_supported = if linear.execution == SERIAL_EXECUTION_PROVIDER {
        linear.workers == NonZeroUsize::MIN
    } else {
        parallel_host
            && scalar_domain == eqiora_core::ScalarDomain::Real
            && linear.solver.reduction() == ReductionPolicy::Reproducible
    };
    if linear.scalar_domain != scalar_domain
        || !linear.planning_audit_is_coherent()
        || !placement_supported
    {
        return Err(invalid(
            "linear solver, preconditioner, reduction, or placement is unsupported",
        ));
    }
    linear
        .capabilities
        .require_problem(&linear.solver, scalar_domain, ScalarType::F64, properties)
}
