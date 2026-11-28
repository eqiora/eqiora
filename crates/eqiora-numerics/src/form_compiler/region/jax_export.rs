//! Export an already bound 2D scalar Q1 form using the native basis and pairings.
use super::super::bilinear::Basis;
use super::*;
use crate::discrete_space::{DiscreteSpace, PhysicalBasisTabulation};
use eqiora_meshing::{AffineGeometryMap, GeometryMap, QuadratureRule};
use serde_json::{Value, json};

/// Physical coordinates indexed by cell, quadrature point and spatial axis.
type QuadraturePoints = Vec<Vec<Vec<f64>>>;

struct HeatTerm<'a> {
    input: &'static str,
    bilinear: Option<&'a Term<f64>>,
    coefficient: &'a Data<f64>,
}

impl HeatTerm<'_> {
    fn evaluate(&self, point: &[f64]) -> Result<f64, Diagnostic> {
        let value = self.coefficient.evaluate(point)?;
        self.bilinear
            .map_or(Ok(value), |term| term.require_coefficient(value))
    }
}

impl BoundRegionForm<f64> {
    pub(crate) fn require_jax_heat_form(&self) -> Result<(), Diagnostic> {
        let ([field], [row]) = (self.fields.as_slice(), self.form.rows.as_slice()) else {
            return Err(invalid(
                "experimental heat export requires a single scalar equation",
            ));
        };
        if self.form.dimension != 2
            || field.components != 1
            || field.space
                != eqiora_realization::Space::continuous_lagrange(std::num::NonZeroU16::MIN)
            || field.range.len() != 4
            || !self.eliminations.is_empty()
            // Trial fluxes retain the constitutive witness for a volume term.
            // The native volume evaluator skips them in the prescribed flux load.
            || row.flux.iter().any(|flux| !matches!(flux, flux::FluxTerm::Trial(_)))
            || !row.components.is_empty()
            || !row.dyadics.is_empty()
        {
            return Err(invalid(
                "experimental heat export requires a Cartesian scalar Q1 volume form",
            ));
        }
        if !row.terms.iter().any(|term| term.derivative)
            || !row.terms.iter().any(|term| !term.derivative)
            || row.terms.iter().any(|term| {
                term.trial != field.field
                    || match term.derivative {
                        true => term.pairing != Pairing::Value,
                        false => term.pairing != Pairing::Gradient || !term.positive_diffusion,
                    }
            })
        {
            return Err(invalid(
                "experimental heat requires a scalar storage rate and isotropic self-diffusion",
            ));
        }
        Ok(())
    }

    fn heat_terms(&self) -> Result<Vec<HeatTerm<'_>>, Diagnostic> {
        let [row] = self.form.rows.as_slice() else {
            return Err(invalid("experimental heat requires one equation"));
        };
        let [source] = row.forcing.as_slice() else {
            return Err(invalid("experimental heat export requires scalar forcing"));
        };
        Ok(row
            .terms
            .iter()
            .map(|term| HeatTerm {
                input: if term.derivative { "rate" } else { "state" },
                bilinear: Some(term),
                coefficient: &term.coefficient,
            })
            .chain(std::iter::once(HeatTerm {
                input: "one",
                bilinear: None,
                coefficient: source,
            }))
            .collect())
    }

    fn physical_points(
        &self,
        geometries: &[AffineGeometryMap],
        quadrature: &QuadratureRule,
    ) -> Result<QuadraturePoints, Diagnostic> {
        geometries
            .iter()
            .map(|geom| {
                self.validate_geometry(geom, quadrature)?;
                quadrature
                    .points()
                    .iter()
                    .map(|qp| {
                        let mut point = vec![0.; self.form.dimension];
                        geom.map_point(&qp.coordinates, &mut point)?;
                        Ok(point)
                    })
                    .collect()
            })
            .collect()
    }

    pub(crate) fn jax_native_coefficients(
        &self,
        geometries: &[AffineGeometryMap],
        quadrature: &QuadratureRule,
    ) -> Result<Vec<Vec<Vec<f64>>>, Diagnostic> {
        let points = self.physical_points(geometries, quadrature)?;
        self.heat_terms()?
            .iter()
            .map(|term| {
                points
                    .iter()
                    .map(|cell| cell.iter().map(|p| term.evaluate(p)).collect())
                    .collect()
            })
            .collect()
    }

    pub(crate) fn jax_terms(
        &self,
        geometries: &[AffineGeometryMap],
        quadrature: &QuadratureRule,
        parameters: &mut Vec<RawId>,
    ) -> Result<(QuadraturePoints, Vec<Value>), Diagnostic> {
        let [field] = self.fields.as_slice() else {
            return Err(invalid("experimental heat requires one scalar field"));
        };
        let terms = self.heat_terms()?;
        let space = DiscreteSpace::new(field.space, self.reference)?;
        let points = self.physical_points(geometries, quadrature)?;
        let mut tables = vec![Vec::with_capacity(geometries.len()); terms.len()];
        for geom in geometries {
            let mut local = vec![Vec::new(); terms.len()];
            for qp in quadrature.points() {
                let table = space.tabulate_field_on(geom, &qp.coordinates, 1)?;
                let scale = self.row_multipliers[0] * qp.weight * geom.measure_scale();
                for (term, output) in terms.iter().zip(&mut local) {
                    let mut rows = Vec::with_capacity(4);
                    for i in 0..4 {
                        let test = basis(&table, i)?;
                        let values = if let Some(bilinear) = term.bilinear {
                            (0..4)
                                .map(
                                    |j| Ok(scale * bilinear.pairing.entry(test, basis(&table, j)?)),
                                )
                                .collect::<Result<Vec<_>, Diagnostic>>()?
                        } else {
                            vec![-scale * test.value[0]]
                        };
                        rows.push(values);
                    }
                    output.push(rows);
                }
            }
            for (table, cell) in tables.iter_mut().zip(local) {
                table.push(cell);
            }
        }
        let terms = terms
            .into_iter()
            .zip(tables)
            .map(|(term, weights)| {
                let expr = term.coefficient.jax_expression(parameters)?;
                Ok(json!({"input":term.input,"expr":expr,"weights":weights,"positive":term.bilinear.is_some_and(|v| v.positive_diffusion)}))
            })
            .collect::<Result<Vec<_>, Diagnostic>>()?;
        Ok((points, terms))
    }
}

fn basis(table: &PhysicalBasisTabulation, index: usize) -> Result<Basis<'_>, Diagnostic> {
    let (Some(value), Some(gradient)) = (table.value(index), table.gradient(index)) else {
        return Err(invalid("missing scalar Q1 test or trial basis"));
    };
    Ok(Basis { value, gradient })
}
