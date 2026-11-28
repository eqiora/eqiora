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
    let native = plan
        .linear_native()
        .ok_or_else(|| PyTypeError::new_err("expected a spatial Plan"))?;
    let mut data = native
        .experimental_jax_heat_export()
        .map_err(|d| validation_error(py, &[d]))?;
    // Source aliases belong to the Model document. A reloaded artifact may
    // carry only the canonical IDs, which remain valid parameter selectors.
    let model = plan.model.borrow(py);
    let mut names = std::collections::BTreeMap::<String, Vec<&str>>::new();
    if let Ok(document) = model.document() {
        for (name, id) in document.aliases() {
            names.entry(id.ulid().to_string()).or_default().push(name);
        }
    }
    let parameters = data
        .get_mut("parameters")
        .and_then(Value::as_array_mut)
        .ok_or_else(|| PyTypeError::new_err("missing experimental heat parameter table"))?;
    for parameter in parameters {
        let id = parameter
            .get("id")
            .and_then(Value::as_str)
            .ok_or_else(|| PyTypeError::new_err("missing experimental heat parameter ID"))?;
        parameter["names"] = serde_json::json!(names.get(id).map_or(&[][..], Vec::as_slice));
    }
    python_data(py, &data)
}
