use std::borrow::Cow;
use std::sync::Arc;

use pyo3::intern;
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyDict, PyInt, PyList, PyString};

use pyo3::IntoPyObjectExt;
use serde::Serialize;

use crate::build_tools::{composed_name, py_schema_err};
use crate::definitions::DefinitionsBuilder;
use crate::serializers::SerializationState;
use crate::tools::{BuildHashSet, SchemaDict};

use super::{
    BuildSerializer, CombinedSerializer, SerMode, TypeSerializer, infer_json_key, infer_serialize, infer_to_python,
    py_err_se_err,
};

pub struct LiteralSerializer {
    /// (both `None` rather than empty: most literals expect values of one kind only, and even an empty boxed set
    /// is an allocation to make at build and to free)
    expected_int: Option<Box<BuildHashSet<i64>>>,
    expected_str: Option<Box<BuildHashSet<String>>>,
    expected_py: Option<Py<PyList>>,
    name: String,
    /// the exact `str` objects among the expected values (whose strings are all in `expected_str`): the value
    /// mostly *is* one of these, which is quicker to see than to look its string up
    expected_str_objects: Box<[Py<PyString>]>,
}

/// (an absent set printed as the empty set it stands for)
struct OrEmpty<'a, T>(&'a Option<Box<BuildHashSet<T>>>);

impl<T: std::fmt::Debug> std::fmt::Debug for OrEmpty<'_, T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self.0 {
            Some(set) => set.fmt(f),
            None => f.write_str("{}"),
        }
    }
}

// (what `#[derive(Debug)]` printed while the sets were always there)
impl std::fmt::Debug for LiteralSerializer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        crate::tools::debug_struct(
            f,
            "LiteralSerializer",
            &[
                ("expected_int", &OrEmpty(&self.expected_int)),
                ("expected_str", &OrEmpty(&self.expected_str)),
                ("expected_py", &self.expected_py),
                ("name", &self.name),
                ("expected_str_objects", &self.expected_str_objects),
            ],
        )
    }
}

impl BuildSerializer for LiteralSerializer {
    const EXPECTED_TYPE: &'static str = "literal";

    fn build(
        schema: &Bound<'_, PyDict>,
        _config: Option<&Bound<'_, PyDict>>,
        _definitions: &mut DefinitionsBuilder<Arc<CombinedSerializer>>,
    ) -> PyResult<Arc<CombinedSerializer>> {
        let expected: Bound<'_, PyList> = schema.get_as_req(intern!(schema.py(), "expected"))?;

        if expected.is_empty() {
            return py_schema_err!("`expected` should have length > 0");
        }
        let mut expected_int = BuildHashSet::default();
        let mut expected_str = BuildHashSet::default();
        let mut expected_str_objects = Vec::with_capacity(expected.len());
        let py = expected.py();
        // only created if needed (bools and non int/str values)
        let mut expected_py: Option<Bound<'_, PyList>> = None;
        let mut repr_args: Vec<Bound<'_, PyString>> = Vec::with_capacity(expected.len());
        for item in expected {
            repr_args.push(item.repr()?);
            if let Ok(bool) = item.cast::<PyBool>() {
                expected_py.get_or_insert_with(|| PyList::empty(py)).append(bool)?;
            } else if let Some(int) = extract_int(&item) {
                expected_int.insert(int);
            } else if let Ok(py_str) = item.cast::<PyString>() {
                expected_str.insert(py_str.to_str()?.to_string());
                if let Ok(exact_str) = item.cast_exact::<PyString>() {
                    expected_str_objects.push(exact_str.clone().unbind());
                }
            } else {
                expected_py.get_or_insert_with(|| PyList::empty(py)).append(item)?;
            }
        }

        Ok(Arc::new(
            Self {
                expected_int: (!expected_int.is_empty()).then(|| Box::new(expected_int)),
                expected_str: (!expected_str.is_empty()).then(|| Box::new(expected_str)),
                expected_py: expected_py.map(Into::into),
                name: composed_name(
                    Self::EXPECTED_TYPE,
                    &repr_args.iter().map(|r| r.to_str()).collect::<PyResult<Vec<_>>>()?,
                    ",",
                ),
                expected_str_objects: expected_str_objects.into_boxed_slice(),
            }
            .into(),
        ))
    }
}

/// `item.extract::<i64>().ok()`, without creating (and discarding) a Python `TypeError` for the very
/// common case of objects that cannot be interpreted as an integer at all (e.g. `str` literals).
fn extract_int(item: &Bound<'_, PyAny>) -> Option<i64> {
    // SAFETY: PyIndex_Check only inspects the type's slots
    if item.is_instance_of::<PyInt>() || unsafe { pyo3::ffi::PyIndex_Check(item.as_ptr()) } != 0 {
        item.extract().ok()
    } else {
        None
    }
}

enum OutputValue<'py> {
    OkInt(i64),
    OkStr(Bound<'py, PyString>),
    Ok,
    Fallback,
}

impl LiteralSerializer {
    fn check<'py>(&self, value: &Bound<'py, PyAny>, state: &SerializationState<'py>) -> PyResult<OutputValue<'py>> {
        if state.check.enabled() {
            // (what the checks below come to for one of the expected `str` objects themselves)
            if self.expected_str_objects.iter().any(|s| s.as_ptr() == value.as_ptr()) {
                // SAFETY: the value is that exact `str` object
                let exact_str = unsafe { value.cast_unchecked::<PyString>() }.clone();
                return Ok(OutputValue::OkStr(exact_str));
            }
            if let Some(expected_int) = &self.expected_int
                && !value.is_instance_of::<PyBool>()
                && let Some(int) = extract_int(value)
                && expected_int.contains(&int)
            {
                return Ok(OutputValue::OkInt(int));
            }
            if let Some(expected_str) = &self.expected_str
                && let Ok(py_str) = value.cast::<PyString>()
            {
                let s = py_str.to_str()?;
                if expected_str.contains(s) {
                    // the value as an exact `str` - which it mostly is already
                    let exact_str = match py_str.is_exact_instance_of::<PyString>() {
                        true => py_str.clone(),
                        false => PyString::new(value.py(), s),
                    };
                    return Ok(OutputValue::OkStr(exact_str));
                }
            }

            if let Some(ref expected_py) = self.expected_py
                && expected_py.bind(value.py()).contains(value)?
            {
                return Ok(OutputValue::Ok);
            }
            Ok(OutputValue::Fallback)
        } else {
            Ok(OutputValue::Ok)
        }
    }
}

impl_py_gc_traverse!(LiteralSerializer { expected_py });

impl TypeSerializer for LiteralSerializer {
    // (kept out of the `CombinedSerializer` dispatch, which stays a thin switch that way)
    #[inline(never)]
    fn to_python<'py>(&self, value: &Bound<'py, PyAny>, state: &mut SerializationState<'py>) -> PyResult<Py<PyAny>> {
        let py = value.py();
        // The value mostly *is* one of the expected `str` objects, and the outcome for that is the value itself
        // whatever the mode and check level: `OkStr` of it below with checks enabled, else `Ok` and inference
        // handing an exact `str` back as is - short of the depth limit in JSON mode, which is left to that path.
        if self.expected_str_objects.iter().any(|s| s.as_ptr() == value.as_ptr())
            && (state.check.enabled() || !(state.extra.mode.is_json() && state.rec_guard.at_depth_limit()))
        {
            return Ok(value.clone().unbind());
        }
        match self.check(value, state)? {
            OutputValue::OkInt(int) => match state.extra.mode {
                SerMode::Json => int.into_py_any(py),
                _ => Ok(value.clone().unbind()),
            },
            OutputValue::OkStr(s) => match state.extra.mode {
                SerMode::Json => Ok(s.into()),
                _ => Ok(value.clone().unbind()),
            },
            OutputValue::Ok => infer_to_python(value, state),
            OutputValue::Fallback => {
                state.warn_fallback_py(self.get_name(), value)?;
                infer_to_python(value, state)
            }
        }
    }
    fn json_key<'a, 'py>(
        &self,
        key: &'a Bound<'py, PyAny>,
        state: &mut SerializationState<'py>,
    ) -> PyResult<Cow<'a, str>> {
        match self.check(key, state)? {
            OutputValue::OkInt(int) => Ok(Cow::Owned(int.to_string())),
            OutputValue::OkStr(s) => Ok(Cow::Owned(s.to_string_lossy().into_owned())),
            OutputValue::Ok => infer_json_key(key, state),
            OutputValue::Fallback => {
                state.warn_fallback_py(self.get_name(), key)?;
                infer_json_key(key, state)
            }
        }
    }
    fn serde_serialize<'py, S: serde::ser::Serializer>(
        &self,
        value: &Bound<'py, PyAny>,
        serializer: S,
        state: &mut SerializationState<'py>,
    ) -> Result<S::Ok, S::Error> {
        match self.check(value, state).map_err(py_err_se_err)? {
            OutputValue::OkInt(int) => int.serialize(serializer),
            OutputValue::OkStr(s) => s.to_string_lossy().serialize(serializer),
            OutputValue::Ok => infer_serialize(value, serializer, state),
            OutputValue::Fallback => {
                state.warn_fallback_ser::<S>(self.get_name(), value)?;
                infer_serialize(value, serializer, state)
            }
        }
    }

    fn get_name(&self) -> &str {
        &self.name
    }
}
