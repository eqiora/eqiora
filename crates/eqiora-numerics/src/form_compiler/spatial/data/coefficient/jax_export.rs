//! Translate the native coefficient DAG into the restricted Stage 0 instruction set.
use super::*;
use eqiora_core::RawId;
use serde_json::{Value, json};

impl Data<f64> {
    pub(in crate::form_compiler) fn jax_expression(
        &self,
        parameters: &mut Vec<RawId>,
    ) -> Result<Vec<Value>, Diagnostic> {
        // Postfix traversal with explicit work storage. Bound expansion of shared DAG nodes.
        enum Next<'a> {
            Visit(Expression<'a, f64>),
            Emit(&'static str),
        }
        let mut work = vec![Next::Visit(Expression::Data(self))];
        let mut ops = Vec::new();
        let mut visits = 0;
        while let Some(next) = work.pop() {
            visits += 1;
            if visits > 65_536 {
                return Err(crate::form_compiler::spatial::invalid(
                    "coefficient exceeds the experimental JAX expression budget",
                ));
            }
            let node = match next {
                // The native affine projection of a linear law can have no external
                // inputs, e.g. the time-derivative column of constant heat capacity.
                // Its numerical value then belongs to the fixed data.
                Next::Visit(Expression::Data(data))
                    if matches!(data.0.as_ref(), Node::Affine(_))
                        && data.constant_in_direction(&|_| 1.)? =>
                {
                    ops.push(json!(["constant", data.evaluate(&[0., 0.])?]));
                    continue;
                }
                Next::Visit(node) => node.algebra(),
                Next::Emit(op) => {
                    ops.push(json!([op]));
                    continue;
                }
            };
            let binary = match node {
                Algebra::Constant(value) => {
                    ops.push(json!(["constant", value]));
                    continue;
                }
                Algebra::Alias(child) => {
                    work.push(Next::Visit(child));
                    continue;
                }
                Algebra::Neg(child) => {
                    work.extend([Next::Emit("neg"), Next::Visit(child)]);
                    continue;
                }
                Algebra::Input(
                    _,
                    Input::Scalar {
                        data,
                        imaginary: false,
                    },
                    _,
                ) => {
                    work.push(Next::Visit(Expression::Data(data)));
                    continue;
                }
                Algebra::Input(_, input, coord)
                    if !coord.is_imaginary()
                        && coord.component_index().is_empty()
                        && coord.spatial_derivative_axes().is_empty() =>
                {
                    let op =
                        match (input, coord.symbol()) {
                            (Input::BoundScalar { .. }, SymbolRef::Time) => json!(["time"]),
                            (Input::BoundScalar { .. }, SymbolRef::Parameter(id)) => {
                                let raw = id.erase();
                                let i = parameters.iter().position(|&p| p == raw).unwrap_or_else(
                                    || {
                                        parameters.push(raw);
                                        parameters.len() - 1
                                    },
                                );
                                json!(["parameter", i])
                            }
                            (Input::Coordinate { axis, .. }, SymbolRef::Coordinate { .. }) => {
                                json!(["coordinate", axis])
                            }
                            _ => return Err(unsupported()),
                        };
                    ops.push(op);
                    continue;
                }
                Algebra::Add(a, b) => ("add", a, b),
                Algebra::Sub(a, b) => ("sub", a, b),
                Algebra::Mul(a, b) => ("mul", a, b),
                Algebra::Div(a, b) => ("div", a, b),
                _ => return Err(unsupported()),
            };
            work.extend([
                Next::Emit(binary.0),
                Next::Visit(binary.2),
                Next::Visit(binary.1),
            ]);
        }
        Ok(ops)
    }
}

fn unsupported() -> Diagnostic {
    crate::form_compiler::spatial::invalid(
        "unsupported input or operation in experimental JAX coefficient",
    )
}
