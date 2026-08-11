use std::fmt::Debug;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock};

use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyTuple, PyType};
use pyo3::{PyTraverseError, PyVisit};
use type_serializers::any::AnySerializer;

use crate::definitions::{Definitions, DefinitionsBuilder};
use crate::py_gc::{PyGcSnapshot, PyGcTraverse};

pub(crate) use config::{BytesMode, SerializationConfig};
pub use errors::{PydanticSerializationError, PydanticSerializationUnexpectedValue};
pub(crate) use extra::{Extra, SerMode, SerializationState, WarningSite, WarningsMode};
pub use shared::CombinedSerializer;
pub(crate) use shared::HumanFormatter;
use shared::{BuildSerializer, to_json_bytes};

mod computed_fields;
mod config;
mod errors;
mod extra;
mod fields;
mod filter;
mod infer;
mod ob_type;
mod polymorphism_trampoline;
mod prebuilt;
pub mod ser;
mod shared;
mod type_serializers;

#[derive(FromPyObject)]
pub enum WarningsArg {
    Bool(bool),
    Literal(WarningsMode),
}

#[pyclass(module = "pydantic_core._pydantic_core", frozen)]
#[derive(Debug)]
pub struct SchemaSerializer {
    serializer: Arc<CombinedSerializer>,
    definitions: Definitions<Arc<CombinedSerializer>>,
    expected_json_size: AtomicUsize,
    config: SerializationConfig,
    // References to the Python schema and config objects are saved to enable
    // reconstructing the object for pickle support (see `__reduce__`).
    py_schema: Py<PyDict>,
    py_config: Option<Py<PyDict>>,
    /// What `py_gc_traverse` reports (it never changes once built), see `__traverse__`.
    gc_snapshot: OnceLock<PyGcSnapshot>,
}

impl_py_gc_traverse!(SchemaSerializer {
    serializer,
    definitions,
    py_schema,
    py_config,
});

impl SchemaSerializer {
    pub fn py_new(
        schema: Bound<'_, PyDict>,
        config: Option<&Bound<'_, PyDict>>,
        _use_prebuilt: bool,
    ) -> PyResult<Self> {
        // use_prebuilt=true by default, but false during rebuilds to avoid stale references
        // to old serializers (see https://github.com/pydantic/pydantic/issues/12446)
        let mut definitions_builder = DefinitionsBuilder::new(_use_prebuilt);
        let serializer = CombinedSerializer::build(schema.cast()?, config, &mut definitions_builder)?;
        Ok(Self {
            serializer,
            definitions: definitions_builder.finish()?,
            expected_json_size: AtomicUsize::new(1024),
            config: SerializationConfig::from_config(config)?,
            py_schema: schema.into(),
            py_config: match config {
                Some(c) if !c.is_empty() => Some(c.clone().into()),
                _ => None,
            },
            gc_snapshot: OnceLock::new(),
        })
    }
}

impl From<WarningsArg> for WarningsMode {
    fn from(warnings: WarningsArg) -> Self {
        match warnings {
            WarningsArg::Bool(b) => b.into(),
            WarningsArg::Literal(mode) => mode,
        }
    }
}

impl SchemaSerializer {
    // (inlined into both the pyo3 exposed method and the `fast_methods` entry point)
    #[allow(clippy::too_many_arguments, clippy::inline_always)]
    #[inline(always)]
    pub(crate) fn to_python_impl(
        &self,
        py: Python,
        value: &Bound<'_, PyAny>,
        mode: SerMode,
        include: Option<Bound<'_, PyAny>>,
        exclude: Option<Bound<'_, PyAny>>,
        by_alias: Option<bool>,
        exclude_unset: bool,
        exclude_defaults: bool,
        exclude_none: bool,
        exclude_computed_fields: bool,
        round_trip: bool,
        warnings_mode: WarningsMode,
        fallback: Option<Bound<'_, PyAny>>,
        serialize_as_any: bool,
        polymorphic_serialization: Option<bool>,
        context: Option<Bound<'_, PyAny>>,
        warning_site: Option<&WarningSite>,
    ) -> PyResult<Py<PyAny>> {
        let extra = Extra::new(
            py,
            mode,
            by_alias,
            exclude_unset,
            exclude_defaults,
            exclude_none,
            exclude_computed_fields,
            round_trip,
            false,
            fallback,
            serialize_as_any,
            polymorphic_serialization,
            context,
        );
        let mut state = SerializationState::new(self.config, warnings_mode, include, exclude, extra)?;
        let v = self.serializer.to_python(value, &mut state)?;
        state.warnings.final_check_from(py, warning_site)?;
        Ok(v)
    }

    // (inlined into both the pyo3 exposed method and the `fast_methods` entry point)
    #[allow(clippy::too_many_arguments, clippy::inline_always)]
    #[inline(always)]
    pub(crate) fn to_json_impl(
        &self,
        py: Python,
        value: &Bound<'_, PyAny>,
        indent: Option<usize>,
        ensure_ascii: bool,
        include: Option<Bound<'_, PyAny>>,
        exclude: Option<Bound<'_, PyAny>>,
        by_alias: Option<bool>,
        exclude_unset: bool,
        exclude_defaults: bool,
        exclude_none: bool,
        exclude_computed_fields: bool,
        round_trip: bool,
        warnings_mode: WarningsMode,
        fallback: Option<Bound<'_, PyAny>>,
        serialize_as_any: bool,
        polymorphic_serialization: Option<bool>,
        context: Option<Bound<'_, PyAny>>,
    ) -> PyResult<Py<PyAny>> {
        let bytes = self.to_json_vec(
            py,
            value,
            indent,
            ensure_ascii,
            include,
            exclude,
            by_alias,
            exclude_unset,
            exclude_defaults,
            exclude_none,
            exclude_computed_fields,
            round_trip,
            warnings_mode,
            fallback,
            serialize_as_any,
            polymorphic_serialization,
            context,
            None,
        )?;
        let py_bytes = PyBytes::new(py, &bytes);
        Ok(py_bytes.into())
    }

    /// `to_json()` up to the JSON document, as raw (UTF-8) bytes.
    #[allow(clippy::too_many_arguments, clippy::inline_always)]
    #[inline(always)]
    pub(crate) fn to_json_vec(
        &self,
        py: Python,
        value: &Bound<'_, PyAny>,
        indent: Option<usize>,
        ensure_ascii: bool,
        include: Option<Bound<'_, PyAny>>,
        exclude: Option<Bound<'_, PyAny>>,
        by_alias: Option<bool>,
        exclude_unset: bool,
        exclude_defaults: bool,
        exclude_none: bool,
        exclude_computed_fields: bool,
        round_trip: bool,
        warnings_mode: WarningsMode,
        fallback: Option<Bound<'_, PyAny>>,
        serialize_as_any: bool,
        polymorphic_serialization: Option<bool>,
        context: Option<Bound<'_, PyAny>>,
        warning_site: Option<&WarningSite>,
    ) -> PyResult<Vec<u8>> {
        let extra = Extra::new(
            py,
            SerMode::Json,
            by_alias,
            exclude_unset,
            exclude_defaults,
            exclude_none,
            exclude_computed_fields,
            round_trip,
            false,
            fallback,
            serialize_as_any,
            polymorphic_serialization,
            context,
        );
        let mut state = SerializationState::new(self.config, warnings_mode, include, exclude, extra)?;
        let expected_json_size = self.expected_json_size.load(Ordering::Relaxed);
        let bytes = to_json_bytes(
            value,
            &self.serializer,
            &mut state,
            indent,
            ensure_ascii,
            json_buffer_capacity(expected_json_size),
        )?;

        state.warnings.final_check_from(py, warning_site)?;

        self.expected_json_size.store(
            next_expected_json_size(expected_json_size, bytes.len()),
            Ordering::Relaxed,
        );
        Ok(bytes)
    }
}

#[pymethods]
impl SchemaSerializer {
    #[new]
    #[pyo3(signature = (schema, config=None, _use_prebuilt=true))]
    fn new_object<'py>(
        schema: Bound<'py, PyDict>,
        config: Option<&Bound<'py, PyDict>>,
        _use_prebuilt: bool,
    ) -> PyResult<Bound<'py, Self>> {
        let py = schema.py();
        let slf = Bound::new(py, Self::py_new(schema, config, _use_prebuilt)?)?;
        if let Some(snapshot) = PyGcSnapshot::take(slf.as_any()) {
            let _ = slf.get().gc_snapshot.set(snapshot);
        }
        Ok(slf)
    }

    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (value, *, mode = None, include = None, exclude = None, by_alias = None,
        exclude_unset = false, exclude_defaults = false, exclude_none = false, exclude_computed_fields = false,
        round_trip = false, warnings = WarningsArg::Bool(true), fallback = None, serialize_as_any = false,
        polymorphic_serialization = None, context = None))]
    pub fn to_python(
        &self,
        py: Python,
        value: &Bound<'_, PyAny>,
        mode: Option<&str>,
        include: Option<Bound<'_, PyAny>>,
        exclude: Option<Bound<'_, PyAny>>,
        by_alias: Option<bool>,
        exclude_unset: bool,
        exclude_defaults: bool,
        exclude_none: bool,
        exclude_computed_fields: bool,
        round_trip: bool,
        warnings: WarningsArg,
        fallback: Option<Bound<'_, PyAny>>,
        serialize_as_any: bool,
        polymorphic_serialization: Option<bool>,
        context: Option<Bound<'_, PyAny>>,
    ) -> PyResult<Py<PyAny>> {
        self.to_python_impl(
            py,
            value,
            mode.into(),
            include,
            exclude,
            by_alias,
            exclude_unset,
            exclude_defaults,
            exclude_none,
            exclude_computed_fields,
            round_trip,
            warnings.into(),
            fallback,
            serialize_as_any,
            polymorphic_serialization,
            context,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (value, *, indent = None, ensure_ascii = false, include = None, exclude = None, by_alias = None,
        exclude_unset = false, exclude_defaults = false, exclude_none = false, exclude_computed_fields = false,
        round_trip = false, warnings = WarningsArg::Bool(true), fallback = None, serialize_as_any = false,
        polymorphic_serialization = None, context = None))]
    pub fn to_json(
        &self,
        py: Python,
        value: &Bound<'_, PyAny>,
        indent: Option<usize>,
        ensure_ascii: Option<bool>,
        include: Option<Bound<'_, PyAny>>,
        exclude: Option<Bound<'_, PyAny>>,
        by_alias: Option<bool>,
        exclude_unset: bool,
        exclude_defaults: bool,
        exclude_none: bool,
        exclude_computed_fields: bool,
        round_trip: bool,
        warnings: WarningsArg,
        fallback: Option<Bound<'_, PyAny>>,
        serialize_as_any: bool,
        polymorphic_serialization: Option<bool>,
        context: Option<Bound<'_, PyAny>>,
    ) -> PyResult<Py<PyAny>> {
        self.to_json_impl(
            py,
            value,
            indent,
            ensure_ascii.unwrap_or(false),
            include,
            exclude,
            by_alias,
            exclude_unset,
            exclude_defaults,
            exclude_none,
            exclude_computed_fields,
            round_trip,
            warnings.into(),
            fallback,
            serialize_as_any,
            polymorphic_serialization,
            context,
        )
    }

    pub fn __reduce__<'py>(slf: &Bound<'py, Self>) -> PyResult<(Bound<'py, PyType>, Bound<'py, PyTuple>)> {
        // Passing _use_prebuilt=false avoids reusing prebuilt serializers when unpickling
        let init_args = (&slf.get().py_schema, &slf.get().py_config, false).into_pyobject(slf.py())?;
        Ok((slf.get_type(), init_args))
    }

    pub fn __repr__(&self) -> String {
        format!(
            "SchemaSerializer(serializer={:#?}, definitions={:#?})",
            self.serializer, self.definitions
        )
    }

    fn __traverse__(&self, visit: PyVisit<'_>) -> Result<(), PyTraverseError> {
        match self.gc_snapshot.get() {
            Some(snapshot) => snapshot.traverse(&visit),
            // (only while taking the snapshot, right after construction)
            None => self.py_gc_traverse(&visit),
        }
    }
}

/// Fast keyword-argument entry points of the hot methods, see `crate::fast_kwargs`.
#[cfg(not(any(PyPy, GraalPy, Py_LIMITED_API)))]
pub(crate) mod fast_methods {
    use pyo3::prelude::*;
    use pyo3::types::PyString;
    use pyo3::{Borrowed, ffi, intern};

    use super::{SchemaSerializer, SerMode, WarningsMode};
    use crate::fast_kwargs::{Fallback, Fast, FastMethod, bool_or, fast_kwargs_function, object, opt_bool, opt_object};

    static TO_PYTHON: FastMethod<15, 1> = FastMethod::new(
        c"to_python",
        [
            "value",
            "mode",
            "include",
            "exclude",
            "by_alias",
            "exclude_unset",
            "exclude_defaults",
            "exclude_none",
            "exclude_computed_fields",
            "round_trip",
            "warnings",
            "fallback",
            "serialize_as_any",
            "polymorphic_serialization",
            "context",
        ],
    );
    static TO_JSON: FastMethod<16, 1> = FastMethod::new(
        c"to_json",
        [
            "value",
            "indent",
            "ensure_ascii",
            "include",
            "exclude",
            "by_alias",
            "exclude_unset",
            "exclude_defaults",
            "exclude_none",
            "exclude_computed_fields",
            "round_trip",
            "warnings",
            "fallback",
            "serialize_as_any",
            "polymorphic_serialization",
            "context",
        ],
    );

    /// # Safety
    ///
    /// `slf` must be a `SchemaSerializer` instance (guaranteed by the method descriptor).
    #[inline]
    unsafe fn this<'a>(py: Python<'_>, slf: *mut ffi::PyObject) -> Borrowed<'a, '_, SchemaSerializer> {
        // SAFETY: caller contract
        unsafe { Borrowed::from_ptr(py, slf).cast_unchecked() }
    }

    /// The `mode: str | None` argument of `to_python`.
    ///
    /// # Safety
    ///
    /// `arg` must be null or a valid borrowed argument pointer.
    #[inline]
    pub(crate) unsafe fn ser_mode(py: Python<'_>, arg: *mut ffi::PyObject) -> Fast<SerMode> {
        // SAFETY: pointer comparisons; type checked before the cast
        unsafe {
            if arg.is_null() || arg == ffi::Py_None() || arg == intern!(py, "python").as_ptr() {
                Ok(SerMode::Python)
            } else if arg == intern!(py, "json").as_ptr() {
                Ok(SerMode::Json)
            } else if ffi::PyUnicode_Check(arg) != 0 {
                match Borrowed::from_ptr(py, arg).cast_unchecked::<PyString>().to_str() {
                    Ok(mode) => Ok(Some(mode).into()),
                    Err(_) => Err(Fallback),
                }
            } else {
                Err(Fallback)
            }
        }
    }

    /// The `warnings: bool | Literal['none', 'warn', 'error']` argument (default `True`).
    ///
    /// # Safety
    ///
    /// `arg` must be null or a valid borrowed argument pointer.
    #[inline]
    pub(crate) unsafe fn warnings_mode(py: Python<'_>, arg: *mut ffi::PyObject) -> Fast<WarningsMode> {
        // SAFETY: pointer comparisons; type checked before the cast
        unsafe {
            if arg.is_null() || arg == ffi::Py_True() {
                Ok(WarningsMode::Warn)
            } else if arg == ffi::Py_False() {
                Ok(WarningsMode::None)
            } else if ffi::PyUnicode_Check(arg) != 0 {
                match Borrowed::from_ptr(py, arg).cast_unchecked::<PyString>().to_str() {
                    Ok("none") => Ok(WarningsMode::None),
                    Ok("warn") => Ok(WarningsMode::Warn),
                    Ok("error") => Ok(WarningsMode::Error),
                    _ => Err(Fallback),
                }
            } else {
                Err(Fallback)
            }
        }
    }

    /// The `indent: int | None` argument of `to_json`; only exact ints inline (anything with an
    /// `__index__` could run user code, which must not happen twice if the call falls back later).
    ///
    /// # Safety
    ///
    /// `arg` must be null or a valid borrowed argument pointer.
    #[inline]
    pub(crate) unsafe fn indent(py: Python<'_>, arg: *mut ffi::PyObject) -> Fast<Option<usize>> {
        // SAFETY: pointer comparison; type checked before extracting
        unsafe {
            if arg.is_null() || arg == ffi::Py_None() {
                Ok(None)
            } else if ffi::PyLong_CheckExact(arg) != 0 {
                Borrowed::from_ptr(py, arg).extract().map(Some).map_err(|_| Fallback)
            } else {
                Err(Fallback)
            }
        }
    }

    unsafe fn to_python(
        py: Python<'_>,
        slf: *mut ffi::PyObject,
        args: *const *mut ffi::PyObject,
        nargs: ffi::Py_ssize_t,
        kwnames: *mut ffi::PyObject,
    ) -> PyResult<*mut ffi::PyObject> {
        // SAFETY: forwarded contract of the C call; argument pointers are borrowed for the call
        unsafe {
            TO_PYTHON.call(
                py,
                slf,
                args,
                nargs,
                kwnames,
                #[inline(always)]
                |a| {
                    let mode = ser_mode(py, a[1])?;
                    let by_alias = opt_bool(a[4])?;
                    let exclude_unset = bool_or(a[5], false)?;
                    let exclude_defaults = bool_or(a[6], false)?;
                    let exclude_none = bool_or(a[7], false)?;
                    let exclude_computed_fields = bool_or(a[8], false)?;
                    let round_trip = bool_or(a[9], false)?;
                    let warnings_mode = warnings_mode(py, a[10])?;
                    let serialize_as_any = bool_or(a[12], false)?;
                    let polymorphic_serialization = opt_bool(a[13])?;
                    Ok(this(py, slf)
                        .get()
                        .to_python_impl(
                            py,
                            &object(py, a[0]),
                            mode,
                            opt_object(py, a[2]).map(Borrowed::to_owned),
                            opt_object(py, a[3]).map(Borrowed::to_owned),
                            by_alias,
                            exclude_unset,
                            exclude_defaults,
                            exclude_none,
                            exclude_computed_fields,
                            round_trip,
                            warnings_mode,
                            opt_object(py, a[11]).map(Borrowed::to_owned),
                            serialize_as_any,
                            polymorphic_serialization,
                            opt_object(py, a[14]).map(Borrowed::to_owned),
                            None,
                        )
                        .map(Py::into_ptr))
                },
            )
        }
    }

    unsafe fn to_json(
        py: Python<'_>,
        slf: *mut ffi::PyObject,
        args: *const *mut ffi::PyObject,
        nargs: ffi::Py_ssize_t,
        kwnames: *mut ffi::PyObject,
    ) -> PyResult<*mut ffi::PyObject> {
        // SAFETY: forwarded contract of the C call; argument pointers are borrowed for the call
        unsafe {
            TO_JSON.call(
                py,
                slf,
                args,
                nargs,
                kwnames,
                #[inline(always)]
                |a| {
                    let indent = indent(py, a[1])?;
                    let ensure_ascii = opt_bool(a[2])?.unwrap_or(false);
                    let by_alias = opt_bool(a[5])?;
                    let exclude_unset = bool_or(a[6], false)?;
                    let exclude_defaults = bool_or(a[7], false)?;
                    let exclude_none = bool_or(a[8], false)?;
                    let exclude_computed_fields = bool_or(a[9], false)?;
                    let round_trip = bool_or(a[10], false)?;
                    let warnings_mode = warnings_mode(py, a[11])?;
                    let serialize_as_any = bool_or(a[13], false)?;
                    let polymorphic_serialization = opt_bool(a[14])?;
                    Ok(this(py, slf)
                        .get()
                        .to_json_impl(
                            py,
                            &object(py, a[0]),
                            indent,
                            ensure_ascii,
                            opt_object(py, a[3]).map(Borrowed::to_owned),
                            opt_object(py, a[4]).map(Borrowed::to_owned),
                            by_alias,
                            exclude_unset,
                            exclude_defaults,
                            exclude_none,
                            exclude_computed_fields,
                            round_trip,
                            warnings_mode,
                            opt_object(py, a[12]).map(Borrowed::to_owned),
                            serialize_as_any,
                            polymorphic_serialization,
                            opt_object(py, a[15]).map(Borrowed::to_owned),
                        )
                        .map(Py::into_ptr))
                },
            )
        }
    }

    /// Install the fast entry points over the pyo3 generated methods of the class.
    pub fn install(py: Python<'_>) -> PyResult<()> {
        let cls = py.get_type::<SchemaSerializer>();
        TO_PYTHON.install(&cls, fast_kwargs_function!(to_python))?;
        TO_JSON.install(&cls, fast_kwargs_function!(to_json))?;
        Ok(())
    }
}

#[cfg(not(any(PyPy, GraalPy, Py_LIMITED_API)))]
pub use fast_methods::install as install_fast_methods;

#[allow(clippy::too_many_arguments)]
#[pyfunction]
#[pyo3(signature = (value, *, indent = None, ensure_ascii = false, include = None, exclude = None, by_alias = true,
    exclude_none = false, round_trip = false, timedelta_mode = "iso8601", temporal_mode = "iso8601",
    bytes_mode = "utf8",  inf_nan_mode = "constants", serialize_unknown = false, fallback = None,
    serialize_as_any = false, polymorphic_serialization = None, context = None))]
pub fn to_json(
    py: Python,
    value: &Bound<'_, PyAny>,
    indent: Option<usize>,
    ensure_ascii: Option<bool>,
    include: Option<Bound<'_, PyAny>>,
    exclude: Option<Bound<'_, PyAny>>,
    by_alias: bool,
    exclude_none: bool,
    round_trip: bool,
    timedelta_mode: &str,
    temporal_mode: &str,
    bytes_mode: &str,
    inf_nan_mode: &str,
    serialize_unknown: bool,
    fallback: Option<Bound<'_, PyAny>>,
    serialize_as_any: bool,
    polymorphic_serialization: Option<bool>,
    context: Option<Bound<'_, PyAny>>,
) -> PyResult<Py<PyAny>> {
    let config = SerializationConfig::from_args(timedelta_mode, temporal_mode, bytes_mode, inf_nan_mode)?;
    let extra = Extra::new(
        py,
        SerMode::Json,
        Some(by_alias),
        false,
        false,
        exclude_none,
        false,
        round_trip,
        serialize_unknown,
        fallback,
        serialize_as_any,
        polymorphic_serialization,
        context,
    );
    let mut state = SerializationState::new(config, WarningsMode::None, include, exclude, extra)?;
    let expected_json_size = TO_JSON_EXPECTED_SIZE.load(Ordering::Relaxed);
    let bytes = to_json_bytes(
        value,
        AnySerializer::get(),
        &mut state,
        indent,
        ensure_ascii.unwrap_or(false),
        json_buffer_capacity(expected_json_size),
    )?;
    state.final_check(py)?;
    TO_JSON_EXPECTED_SIZE.store(
        next_expected_json_size(expected_json_size, bytes.len()),
        Ordering::Relaxed,
    );
    let py_bytes = PyBytes::new(py, &bytes);
    Ok(py_bytes.into())
}

/// The output size `to_json()` goes by for its buffer (see `next_expected_json_size()`).
static TO_JSON_EXPECTED_SIZE: AtomicUsize = AtomicUsize::new(1024);

/// The capacity to give the output buffer for an expected output size: some headroom, so that a run of similar
/// but not identical sizes doesn't reallocate (and copy) it while it gets written.
fn json_buffer_capacity(expected_json_size: usize) -> usize {
    expected_json_size + expected_json_size / 4 + 32
}

/// The output size to expect next: following the actual sizes up at once and down slowly (by an eighth of the
/// way), so that alternating small and large outputs don't reallocate the buffer over and over for the large ones
/// (an over-sized buffer for a small one costing next to nothing) - capped, not to hold on to an outlier for long.
fn next_expected_json_size(expected_json_size: usize, actual: usize) -> usize {
    const CAP: usize = 1 << 20;
    if actual >= expected_json_size {
        actual.min(CAP)
    } else {
        expected_json_size - (expected_json_size - actual) / 8
    }
}

#[allow(clippy::too_many_arguments)]
#[pyfunction]
#[pyo3(signature = (value, *, include = None, exclude = None, by_alias = true, exclude_none = false, round_trip = false,
    timedelta_mode = "iso8601", temporal_mode = "iso8601", bytes_mode = "utf8", inf_nan_mode = "constants",
    serialize_unknown = false, fallback = None, serialize_as_any = false, polymorphic_serialization = None, context = None))]
pub fn to_jsonable_python(
    py: Python,
    value: &Bound<'_, PyAny>,
    include: Option<Bound<'_, PyAny>>,
    exclude: Option<Bound<'_, PyAny>>,
    by_alias: bool,
    exclude_none: bool,
    round_trip: bool,
    timedelta_mode: &str,
    temporal_mode: &str,
    bytes_mode: &str,
    inf_nan_mode: &str,
    serialize_unknown: bool,
    fallback: Option<Bound<'_, PyAny>>,
    serialize_as_any: bool,
    polymorphic_serialization: Option<bool>,
    context: Option<Bound<'_, PyAny>>,
) -> PyResult<Py<PyAny>> {
    let config = SerializationConfig::from_args(timedelta_mode, temporal_mode, bytes_mode, inf_nan_mode)?;
    let extra = Extra::new(
        py,
        SerMode::Json,
        Some(by_alias),
        false,
        false,
        exclude_none,
        false,
        round_trip,
        serialize_unknown,
        fallback,
        serialize_as_any,
        polymorphic_serialization,
        context,
    );
    let mut state = SerializationState::new(config, WarningsMode::None, include, exclude, extra)?;
    let v = infer::infer_to_python(value, &mut state)?;
    state.final_check(py)?;
    Ok(v)
}
