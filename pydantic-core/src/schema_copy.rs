//! Rust implementation of `pydantic._internal._generate_schema._copy_schema()` (the Python implementation
//! remains as the reference, and is used if this one isn't available).
use pyo3::exceptions::PyRecursionError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyTuple};

/// Core schemas of pure annotations mirror the (type checked, hence shallow) annotation; this only guards
/// against unbounded recursion (the Python implementation would raise a `RecursionError` as well).
const MAX_DEPTH: usize = 400;

/// Deep copy a core schema generated from a pure annotation (see `_copy_schema()`): (exact) dicts, lists
/// and tuples are copied, recursively, and any other value (immutable leaf values) is shared.
#[pyfunction]
pub fn _copy_schema<'py>(value: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    copy_value(value, 0)
}

fn is_container(value: &Bound<'_, PyAny>) -> bool {
    value.is_exact_instance_of::<PyDict>()
        || value.is_exact_instance_of::<PyList>()
        || value.is_exact_instance_of::<PyTuple>()
}

fn copy_value<'py>(value: &Bound<'py, PyAny>, depth: usize) -> PyResult<Bound<'py, PyAny>> {
    if depth > MAX_DEPTH {
        return Err(PyRecursionError::new_err("maximum recursion depth exceeded"));
    }
    let py = value.py();
    if let Ok(dict) = value.cast_exact::<PyDict>() {
        // (copying the dict wholesale and only replacing the container values is cheaper than inserting every item)
        let copy = dict.copy()?;
        for (k, v) in dict.iter() {
            if is_container(&v) {
                copy.set_item(k, copy_value(&v, depth + 1)?)?;
            }
        }
        Ok(copy.into_any())
    } else if let Ok(list) = value.cast_exact::<PyList>() {
        let items = list
            .iter()
            .map(|v| copy_value(&v, depth + 1))
            .collect::<PyResult<Vec<_>>>()?;
        Ok(PyList::new(py, items)?.into_any())
    } else if let Ok(tuple) = value.cast_exact::<PyTuple>() {
        let items = tuple
            .iter()
            .map(|v| copy_value(&v, depth + 1))
            .collect::<PyResult<Vec<_>>>()?;
        Ok(PyTuple::new(py, items)?.into_any())
    } else {
        Ok(value.clone())
    }
}
