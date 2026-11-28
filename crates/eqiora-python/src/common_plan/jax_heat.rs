//! Private bindings for the opt-in heat experiment.
use super::*;
use pyo3::types::PyList;
use serde_json::Value;

fn python_data<'py>(py: Python<'py>, value: &Value) -> PyResult<Bound<'py, PyAny>> {
    Ok(match value {
        Value::Null => py.None().into_bound(py),
        Value::Bool(v) => v.into_pyobject(py)?.to_owned().into_any(),
        Value::String(v) => v.into_pyobject(py)?.into_any(),
        Value::Number(v) => {
            if let Some(i) = v.as_i64() {
                i.into_pyobject(py)?.into_any()
            } else if let Some(u) = v.as_u64() {
                u.into_pyobject(py)?.into_any()
            } else {
                v.as_f64()
                    .ok_or_else(|| PyTypeError::new_err("invalid numeric export"))?
                    .into_pyobject(py)?
                    .into_any()
            }
        }
        Value::Array(entries) => {
            let result = PyList::empty(py);
            for entry in entries {
                result.append(python_data(py, entry)?)?;
            }
            result.into_any()
        }
        Value::Object(entries) => {
            let result = PyDict::new(py);
            for (key, entry) in entries {
                result.set_item(key, python_data(py, entry)?)?;
            }
            result.into_any()
        }
    })
}

pub(super) fn export<'py>(plan: &PyPlan, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
    let plan = plan
        .linear_native()
        .ok_or_else(|| PyTypeError::new_err("expected a spatial Plan"))?;
    let data = plan
        .experimental_jax_heat_export()
        .map_err(|d| validation_error(py, &[d]))?;
    python_data(py, &data)
}
