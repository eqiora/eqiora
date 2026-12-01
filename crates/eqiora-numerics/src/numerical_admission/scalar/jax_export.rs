//! In-memory CPU experiment over the existing resolved Cartesian heat plan.
use super::*;
use crate::form_compiler::region::BoundRegionForm;
use crate::form_compiler::spatial::InputPoint;
use crate::region_assembly::mapping::RegionDofMap;
use eqiora_meshing::{AffineGeometryMap, CartesianMesh, MeshGeometry};
use serde_json::{Value, json};

struct HeatSample<'a> {
    mesh: &'a CartesianMesh,
    mapping: RegionDofMap<f64>,
    form: BoundRegionForm<f64>,
    rule: QuadratureRule,
    field: eqiora_core::RawId,
    dirichlet: BTreeMap<usize, f64>,
}

impl CommonSpatialPlan {
    fn jax_heat_sample(&self, t: f64) -> Result<HeatSample<'_>, Diagnostic> {
        self.reauthenticate_portable_realization()?;
        let (
            RecognizedNativeModel::Spatial(equations),
            NativeMeshResources::Cartesian { mesh, .. },
        ) = (
            self.admission.recognized_model(),
            self.admission.resources(),
        )
        else {
            return Err(invalid(
                "experimental heat requires a real Cartesian spatial plan",
            ));
        };
        let region = equations.single()?;
        if !t.is_finite()
            || self.admission.temporal.is_none()
            || !equations.interfaces.is_empty()
            || region.form.motion().is_some()
            || !region.form.kinematics().is_empty()
            || region.form.dimension() != 2
        {
            return Err(invalid(
                "experimental heat requires one fixed 2D transient region",
            ));
        }
        let [(field, ty)] = region.form.fields() else {
            return Err(invalid("experimental heat requires one scalar field"));
        };
        if !ty.shape().is_scalar()
            || ty.scalar_domain() != eqiora_core::ScalarDomain::Real
            || self
                .admission
                .discretizations
                .iter()
                .flat_map(|d| d.field_spaces())
                .any(|f| f.space() != Space::continuous_lagrange(std::num::NonZeroU16::MIN))
        {
            return Err(invalid(
                "experimental heat requires a real scalar Cartesian Q1 field",
            ));
        }
        let laws = region
            .form
            .boundary_laws()
            .get(field)
            .ok_or_else(|| invalid("missing heat boundary laws"))?;
        let support = region.cartesian()?;
        let sides = [BoundarySide::Lower, BoundarySide::Upper];
        for axis in 0..2 {
            for side in sides {
                let law = support
                    .boundaries
                    .get(&(axis, side))
                    .and_then(|id| laws.get(id))
                    .ok_or_else(|| {
                        invalid("experimental heat requires a law on every rectangle side")
                    })?;
                law.require_jax_static_boundary()?;
            }
        }
        let mut bound = equations.clone();
        for region in &mut bound.regions {
            region.form = region.form.bind_inputs(InputPoint::Time(t))?;
        }
        let mut entries = BTreeMap::new();
        let (mapping, input) = bound.cartesian_assembly_with_boundary(
            mesh.mesh(),
            &self.admission.discretizations,
            &self.admission.system_scaling,
            |key, _, value| {
                entries.insert(key, value);
                Ok(Some(value))
            },
        )?;
        let dirichlet = entries
            .into_iter()
            .map(|(key, value)| {
                Ok((
                    mapping
                        .global_dof(key)
                        .ok_or_else(|| invalid("unmapped Dirichlet coordinate"))?,
                    value,
                ))
            })
            .collect::<Result<_, Diagnostic>>()?;
        let [(form, rule)] = input
            .forms
            .try_into()
            .map_err(|_| invalid("experimental heat requires one bound form"))?;
        form.require_jax_heat_form()?;
        Ok(HeatSample {
            mesh: mesh.mesh(),
            mapping,
            form,
            rule,
            field: *field,
            dirichlet,
        })
    }

    /// Private Stage 0 data for the JAX adapter, in full physical nodal coordinates.
    ///
    /// # Errors
    /// Rejects unsupported discretizations, coefficient operations and boundary laws.
    #[doc(hidden)]
    pub fn experimental_jax_heat_export(&self) -> Result<Value, Diagnostic> {
        let sample = self.jax_heat_sample(0.)?;
        let mut parameters = Vec::new();
        let geometries = sample.geometries()?;
        let cells = (0..geometries.len())
            .map(|cell| sample.dofs(cell))
            .collect::<Result<Vec<_>, _>>()?;
        let (points, terms) = sample
            .form
            .jax_terms(&geometries, &sample.rule, &mut parameters)?;
        let ndofs = sample.mapping.full_count();
        let mut coordinates = vec![Vec::new(); ndofs];
        for key in sample.mapping.keys() {
            let i = sample
                .mapping
                .global_dof(key)
                .ok_or_else(|| invalid("unmapped heat coordinate"))?;
            coordinates[i] = sample
                .mesh
                .vertex_coordinates(key.entity)
                .ok_or_else(|| invalid("Q1 heat DOF does not lie on a vertex"))?;
        }
        let parameters = parameters
            .into_iter()
            .map(|id| {
                let literal = self
                    .admission
                    .program()
                    .typed_value(id)
                    .ok_or_else(|| invalid("missing experimental heat parameter value"))?;
                let value = literal
                    .real_scalar_value()
                    .ok_or_else(|| invalid("experimental heat requires a scalar real parameter"))?;
                Ok(json!({
                    "id": id.ulid().to_string(),
                    "shape": literal.value_type().shape().extents(),
                    "unit": value.dim().exponents(),
                    "value": value.value(),
                }))
            })
            .collect::<Result<Vec<_>, Diagnostic>>()?;
        Ok(
            json!({"ndofs":ndofs, "coordinates":coordinates, "cells":cells, "points":points, "parameters":parameters, "terms":terms,
            "dirichlet":sample.dirichlet.into_iter().collect::<Vec<_>>()}),
        )
    }

    /// Evaluate native SI coefficients in term, cell and quadrature-point order.
    ///
    /// # Errors
    /// Rejects unsupported heat forms and invalid native coefficient values.
    #[doc(hidden)]
    pub fn experimental_jax_heat_native_coefficients(
        &self,
        t: f64,
    ) -> Result<Vec<Vec<Vec<f64>>>, Diagnostic> {
        let sample = self.jax_heat_sample(t)?;
        sample
            .form
            .jax_native_coefficients(&sample.geometries()?, &sample.rule)
    }

    /// Native weak residual before Dirichlet elimination in full nodal order.
    /// State and rate are physical SI coefficients, including their trace values.
    ///
    /// # Errors
    /// Rejects unsupported plans and invalid sample coordinates.
    #[doc(hidden)]
    pub fn experimental_jax_heat_native_residual(
        &self,
        t: f64,
        state: &[f64],
        rate: &[f64],
    ) -> Result<Vec<f64>, Diagnostic> {
        let sample = self.jax_heat_sample(t)?;
        let n = sample.mapping.full_count();
        if state.len() != n || rate.len() != n {
            return Err(invalid("heat sample size differs from full nodal layout"));
        }
        let scale = sample.form.fields()[0].scale;
        let mut residual = vec![0.; n];
        for cell in 0..sample.mapping.cell_domains().len() {
            let dofs = sample.dofs(cell)?;
            let local_state = dofs.iter().map(|&i| state[i] / scale).collect::<Vec<_>>();
            let local_rate = dofs.iter().map(|&i| rate[i]).collect::<Vec<_>>();
            let local = sample
                .form
                .prepare_cell(&sample.geometry(cell)?, &sample.rule)?
                .implicit_action(&local_state, Some(&local_rate), None)?;
            for (i, r) in dofs.into_iter().zip(local.residual) {
                residual[i] += r;
            }
        }
        Ok(residual)
    }
}
impl HeatSample<'_> {
    fn geometries(&self) -> Result<Vec<AffineGeometryMap>, Diagnostic> {
        (0..self.mapping.cell_domains().len())
            .map(|cell| self.geometry(cell))
            .collect()
    }
    fn dofs(&self, cell: usize) -> Result<Vec<usize>, Diagnostic> {
        self.mapping
            .cell_field_keys(cell, self.field)?
            .into_iter()
            .map(|key| {
                self.mapping
                    .global_dof(key)
                    .ok_or_else(|| invalid("unmapped scalar heat DOF"))
            })
            .collect()
    }
    fn geometry(&self, cell: usize) -> Result<AffineGeometryMap, Diagnostic> {
        self.mesh
            .geometry_map(MeshEntity::new(2, cell))
            .ok_or_else(|| invalid("missing Cartesian cell geometry"))
    }
}
