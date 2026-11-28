//! Export an already bound 2D scalar Q1 form using the native basis and pairings.
use super::super::bilinear::Basis;
use super::*;
use crate::discrete_space::{DiscreteSpace, PhysicalBasisTabulation};
use eqiora_meshing::{AffineGeometryMap, GeometryMap, QuadratureRule};
use serde_json::{Value, json};

impl BoundRegionForm<f64> {
    pub(crate) fn jax_terms(
        &self,
        geometries: &[AffineGeometryMap],
        quadrature: &QuadratureRule,
        parameters: &mut Vec<RawId>,
    ) -> Result<(Vec<Vec<Vec<f64>>>, Vec<Value>), Diagnostic> {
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
        let [source] = row.forcing.as_slice() else {
            return Err(invalid("experimental heat export requires scalar forcing"));
        };
        if !row.terms.iter().any(|term| term.derivative)
            || !row.terms.iter().any(|term| !term.derivative)
        {
            return Err(invalid(
                "experimental heat export requires storage and a spatial term",
            ));
        }
        let terms = row
            .terms
            .iter()
            .map(|term| {
                if term.trial != field.field {
                    return Err(invalid("experimental heat term references another field"));
                }
                Ok((
                    if term.derivative { "rate" } else { "state" },
                    Some(term.pairing),
                    &term.coefficient,
                    term.positive_diffusion,
                ))
            })
            .chain(std::iter::once(Ok(("one", None, source, false))))
            .collect::<Result<Vec<_>, _>>()?;
        let space = DiscreteSpace::new(field.space, self.reference)?;
        let mut points = Vec::with_capacity(geometries.len());
        let mut tables = vec![Vec::with_capacity(geometries.len()); terms.len()];
        for geom in geometries {
            self.validate_geometry(geom, quadrature)?;
            let mut positions = Vec::new();
            let mut local = vec![Vec::new(); terms.len()];
            for qp in quadrature.points() {
                let mut point = vec![0.; 2];
                geom.map_point(&qp.coordinates, &mut point)?;
                positions.push(point);
                let table = space.tabulate_field_on(geom, &qp.coordinates, 1)?;
                let scale = self.row_multipliers[0] * qp.weight * geom.measure_scale();
                for (term, output) in terms.iter().zip(&mut local) {
                    let mut rows = Vec::with_capacity(4);
                    for i in 0..4 {
                        let test = basis(&table, i)?;
                        let values = if let Some(pairing) = term.1 {
                            (0..4)
                                .map(|j| Ok(scale * pairing.entry(test, basis(&table, j)?)))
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
            points.push(positions);
        }
        let terms = terms
            .into_iter()
            .zip(tables)
            .map(|((input, _, expr, positive), weights)| {
                let expr = expr.jax_expression(parameters)?;
                Ok(json!({"input":input,"expr":expr,"weights":weights,"positive":positive}))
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
