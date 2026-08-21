use std::fmt::Debug;
use std::str::FromStr;
use std::sync::{Arc, OnceLock};

use enum_dispatch::enum_dispatch;
use jiter::{PartialMode, StringCacheMode};

use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::pybacked::PyBackedStr;
use pyo3::types::{PyAny, PyDict, PyString, PyTuple, PyType};
use pyo3::{IntoPyObjectExt, prelude::*};
use pyo3::{PyTraverseError, PyVisit, intern};

use crate::build_tools::{ExtraBehavior, py_schema_error_type};
use crate::definitions::{Definitions, DefinitionsBuilder};
use crate::errors::{LocItem, ValError, ValResult, ValidationError};
use crate::input::{Input, InputType, StringMapping};
use crate::py_gc::{PyGcSnapshot, PyGcTraverse};
use crate::recursion_guard::RecursionState;
use crate::schema_keys::{BuildConfig, ConfigKey, SchemaKeys};
use crate::tools::SchemaDict;
pub(crate) use config::{TemporalUnitMode, ValBytesMode};

mod any;
mod arguments;
mod arguments_v3;
mod bool;
mod bytes;
mod call;
mod callable;
mod chain;
pub(crate) mod complex;
mod config;
mod custom_error;
mod dataclass;
mod date;
mod datetime;
pub(crate) mod decimal;
mod definitions;
mod dict;
mod ellipsis;
mod enum_;
mod float;
pub(crate) mod fraction;
mod frozenset;
mod function;
mod generator;
mod int;
mod is_instance;
mod is_subclass;
mod json;
mod json_or_python;
mod lax_or_strict;
mod list;
mod literal;
mod missing_sentinel;
mod model;
mod model_fields;
mod none;
mod nullable;
mod prebuilt;
mod set;
mod shared;
mod string;
mod time;
mod timedelta;
mod tuple;
mod typed_dict;
mod union;
pub(crate) mod url;
mod uuid;
mod validation_state;
mod with_default;

pub use self::validation_state::{Exactness, ValidationState};
pub use with_default::DefaultType;

#[pyclass(module = "pydantic_core._pydantic_core", name = "Some")]
pub struct PySome {
    #[pyo3(get)]
    value: Py<PyAny>,
}

impl PySome {
    fn new(value: Py<PyAny>) -> Self {
        Self { value }
    }
}

#[pymethods]
impl PySome {
    pub fn __repr__(&self, py: Python) -> PyResult<String> {
        Ok(format!("Some({})", self.value.bind(py).repr()?))
    }

    #[new]
    pub fn py_new(value: Py<PyAny>) -> Self {
        Self { value }
    }

    #[classmethod]
    #[pyo3(signature = (_item, /))]
    pub fn __class_getitem__(cls: Py<PyType>, _item: &Bound<'_, PyAny>) -> Py<PyType> {
        cls
    }

    #[classattr]
    fn __match_args__(py: Python<'_>) -> PyResult<Bound<'_, PyTuple>> {
        (intern!(py, "value"),).into_pyobject(py)
    }
}

#[pyclass(module = "pydantic_core._pydantic_core", frozen)]
#[derive(Debug)]
pub struct SchemaValidator {
    validator: Arc<CombinedValidator>,
    definitions: Definitions<Arc<CombinedValidator>>,
    // References to the Python schema and config objects are saved to enable
    // reconstructing the object for cloudpickle support (see `__reduce__`).
    py_schema: Py<PyAny>,
    py_config: Option<Py<PyDict>>,
    #[pyo3(get)]
    title: Py<PyAny>,
    hide_input_in_errors: bool,
    validation_error_cause: bool,
    cache_str: StringCacheMode,
    /// What `py_gc_traverse` reports (it never changes once built), see `__traverse__`.
    gc_snapshot: OnceLock<PyGcSnapshot>,
}

impl_py_gc_traverse!(SchemaValidator {
    validator,
    definitions,
    py_schema,
    py_config,
});

#[pymethods]
impl SchemaValidator {
    #[new]
    #[pyo3(signature = (schema, config=None, _use_prebuilt=true))]
    fn new_object<'py>(
        py: Python<'py>,
        schema: &Bound<'py, PyAny>,
        config: Option<&Bound<'py, PyDict>>,
        _use_prebuilt: bool,
    ) -> PyResult<Bound<'py, Self>> {
        let slf = Bound::new(py, Self::py_new(py, schema, config, _use_prebuilt)?)?;
        if let Some(snapshot) = PyGcSnapshot::take(slf.as_any()) {
            let _ = slf.get().gc_snapshot.set(snapshot);
        }
        Ok(slf)
    }

    // (inlined into both the pyo3 generated wrapper and the `fast_methods` entry point)
    #[allow(clippy::too_many_arguments, clippy::inline_always)]
    #[inline(always)]
    #[pyo3(signature = (input, *, strict=None, extra=None, from_attributes=None, context=None, self_instance=None, allow_partial=PartialMode::Off, by_alias=None, by_name=None))]
    pub fn validate_python(
        &self,
        py: Python,
        input: &Bound<'_, PyAny>,
        strict: Option<bool>,
        extra: Option<&Bound<'_, PyString>>,
        from_attributes: Option<bool>,
        context: Option<&Bound<'_, PyAny>>,
        self_instance: Option<&Bound<'_, PyAny>>,
        allow_partial: PartialMode,
        by_alias: Option<bool>,
        by_name: Option<bool>,
    ) -> PyResult<Py<PyAny>> {
        let extra_behavior = extra
            .map(|e| ExtraBehavior::from_str(e.to_str()?).map_err(|err| PyValueError::new_err(err.to_string())))
            .transpose()?;

        #[allow(clippy::used_underscore_items)]
        self._validate(
            py,
            input,
            InputType::Python,
            strict,
            extra_behavior,
            from_attributes,
            context,
            self_instance,
            allow_partial,
            by_alias,
            by_name,
        )
        .map_err(|e| self.prepare_validation_err(py, e, InputType::Python))
    }

    // (inlined into both the pyo3 generated wrapper and the `fast_methods` entry point)
    #[allow(clippy::too_many_arguments, clippy::inline_always)]
    #[inline(always)]
    #[pyo3(signature = (input, *, strict=None, extra=None, from_attributes=None, context=None, self_instance=None, by_alias=None, by_name=None))]
    pub fn isinstance_python(
        &self,
        py: Python,
        input: &Bound<'_, PyAny>,
        strict: Option<bool>,
        extra: Option<&Bound<'_, PyString>>,
        from_attributes: Option<bool>,
        context: Option<&Bound<'_, PyAny>>,
        self_instance: Option<&Bound<'_, PyAny>>,
        by_alias: Option<bool>,
        by_name: Option<bool>,
    ) -> PyResult<bool> {
        let extra_behavior = extra
            .map(|e| ExtraBehavior::from_str(e.to_str()?).map_err(|err| PyValueError::new_err(err.to_string())))
            .transpose()?;

        #[allow(clippy::used_underscore_items)]
        match self._validate(
            py,
            input,
            InputType::Python,
            strict,
            extra_behavior,
            from_attributes,
            context,
            self_instance,
            false.into(),
            by_alias,
            by_name,
        ) {
            Ok(_) => Ok(true),
            Err(ValError::InternalErr(err)) => Err(err),
            Err(ValError::Omit) => Err(ValidationError::omit_error()),
            Err(ValError::UseDefault) => Err(ValidationError::use_default_error()),
            Err(ValError::LineErrors(_)) => Ok(false),
        }
    }

    // (inlined into both the pyo3 generated wrapper and the `fast_methods` entry point)
    #[allow(clippy::too_many_arguments, clippy::inline_always)]
    #[inline(always)]
    #[pyo3(signature = (input, *, strict=None, extra=None, context=None, self_instance=None, allow_partial=PartialMode::Off, by_alias=None, by_name=None))]
    pub fn validate_json(
        &self,
        py: Python,
        input: &Bound<'_, PyAny>,
        strict: Option<bool>,
        extra: Option<&Bound<'_, PyString>>,
        context: Option<&Bound<'_, PyAny>>,
        self_instance: Option<&Bound<'_, PyAny>>,
        allow_partial: PartialMode,
        by_alias: Option<bool>,
        by_name: Option<bool>,
    ) -> PyResult<Py<PyAny>> {
        let extra_behavior = extra
            .map(|e| ExtraBehavior::from_str(e.to_str()?).map_err(|err| PyValueError::new_err(err.to_string())))
            .transpose()?;

        let r = match json::validate_json_bytes(input) {
            #[allow(clippy::used_underscore_items)]
            Ok(v_match) => self._validate_json(
                py,
                input,
                v_match.into_inner().as_slice(),
                strict,
                extra_behavior,
                context,
                self_instance,
                allow_partial,
                by_alias,
                by_name,
            ),
            Err(err) => Err(err),
        };
        r.map_err(|e| self.prepare_validation_err(py, e, InputType::Json))
    }

    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (input, *, strict=None, extra=None, context=None, allow_partial=PartialMode::Off, by_alias=None, by_name=None))]
    pub fn validate_strings(
        &self,
        py: Python,
        input: Bound<'_, PyAny>,
        strict: Option<bool>,
        extra: Option<&Bound<'_, PyString>>,
        context: Option<&Bound<'_, PyAny>>,
        allow_partial: PartialMode,
        by_alias: Option<bool>,
        by_name: Option<bool>,
    ) -> PyResult<Py<PyAny>> {
        let t = InputType::String;
        let string_mapping = StringMapping::new_value(input).map_err(|e| self.prepare_validation_err(py, e, t))?;
        let extra_behavior = extra
            .map(|e| ExtraBehavior::from_str(e.to_str()?).map_err(|err| PyValueError::new_err(err.to_string())))
            .transpose()?;

        #[allow(clippy::used_underscore_items)]
        match self._validate(
            py,
            &string_mapping,
            t,
            strict,
            extra_behavior,
            None,
            context,
            None,
            allow_partial,
            by_alias,
            by_name,
        ) {
            Ok(r) => Ok(r),
            Err(e) => Err(self.prepare_validation_err(py, e, t)),
        }
    }

    // (inlined into both the pyo3 generated wrapper and the `fast_methods` entry point)
    #[allow(clippy::too_many_arguments, clippy::inline_always)]
    #[inline(always)]
    #[pyo3(signature = (obj, field_name, field_value, *, strict=None, extra=None,from_attributes=None, context=None, by_alias=None, by_name=None))]
    pub fn validate_assignment(
        &self,
        py: Python,
        obj: Bound<'_, PyAny>,
        field_name: PyBackedStr,
        field_value: Bound<'_, PyAny>,
        strict: Option<bool>,
        extra: Option<&Bound<'_, PyString>>,
        from_attributes: Option<bool>,
        context: Option<&Bound<'_, PyAny>>,
        by_alias: Option<bool>,
        by_name: Option<bool>,
    ) -> PyResult<Py<PyAny>> {
        let extra_behavior = extra
            .map(|e| ExtraBehavior::from_str(e.to_str()?).map_err(|err| PyValueError::new_err(err.to_string())))
            .transpose()?;

        let extra = Extra {
            input_type: InputType::Python,
            strict,
            extra_behavior,
            from_attributes,
            context,
            cache_str: self.cache_str,
            by_alias,
            by_name,
        };

        let guard = &mut RecursionState::default();
        let mut state = ValidationState::new(
            extra,
            guard,
            false.into(),
            Some(field_name.as_py_str().bind(py).clone()),
            None,
        );
        self.validator
            .validate_assignment(py, &obj, &field_name, &field_value, &mut state)
            .map_err(|e| self.prepare_validation_err(py, e, InputType::Python))
    }

    #[pyo3(signature = (*, strict=None, context=None))]
    pub fn get_default_value(
        &self,
        py: Python,
        strict: Option<bool>,
        context: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Py<PyAny>> {
        let extra = Extra {
            input_type: InputType::Python,
            strict,
            extra_behavior: None,
            from_attributes: None,
            context,
            cache_str: self.cache_str,
            by_alias: None,
            by_name: None,
        };
        let recursion_guard = &mut RecursionState::default();
        let mut state = ValidationState::new(extra, recursion_guard, false.into(), None, None);
        let r = self.validator.default_value(py, None::<i64>, &mut state);
        match r {
            Ok(maybe_default) => match maybe_default {
                Some(v) => PySome::new(v).into_py_any(py),
                None => Ok(py.None()),
            },
            Err(e) => Err(self.prepare_validation_err(py, e, InputType::Python)),
        }
    }

    pub fn __reduce__<'py>(slf: &Bound<'py, Self>) -> PyResult<(Bound<'py, PyType>, Bound<'py, PyTuple>)> {
        // Passing _use_prebuilt=false avoids reusing prebuilt serializers when unpickling
        let init_args = (&slf.get().py_schema, &slf.get().py_config, false).into_pyobject(slf.py())?;
        Ok((slf.get_type(), init_args))
    }

    pub fn __repr__(&self, py: Python) -> String {
        format!(
            "SchemaValidator(title={:?}, validator={:#?}, definitions={:#?}, cache_strings={})",
            self.title.extract::<&str>(py).unwrap(),
            self.validator,
            self.definitions,
            match self.cache_str {
                StringCacheMode::All => "True",
                StringCacheMode::Keys => "'keys'",
                StringCacheMode::None => "False",
            }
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

impl SchemaValidator {
    pub fn py_new(
        py: Python,
        schema: &Bound<'_, PyAny>,
        config: Option<&Bound<'_, PyDict>>,
        _use_prebuilt: bool,
    ) -> PyResult<Self> {
        // _use_prebuilt=true by default, but false during rebuilds to avoid stale references
        // to old validators (see pydantic-core issue #1894)
        let mut definitions_builder = DefinitionsBuilder::new(_use_prebuilt);

        let validator = build_validator(schema, config, &mut definitions_builder)?;
        let build_config = BuildConfig::new(config, &mut definitions_builder);
        let definitions = definitions_builder.finish()?;
        let py_schema = schema.clone().unbind();
        let py_config = match config {
            Some(c) if !c.is_empty() => Some(c.clone().into()),
            _ => None,
        };
        let config_title: Option<Bound<'_, PyAny>> = build_config.get_as(ConfigKey::Title)?;
        let title = match config_title {
            Some(t) => t.unbind(),
            None => validator.get_name().into_py_any(py)?,
        };
        let hide_input_in_errors: bool = build_config.get_as(ConfigKey::HideInputInErrors)?.unwrap_or(false);
        let validation_error_cause: bool = build_config.get_as(ConfigKey::ValidationErrorCause)?.unwrap_or(false);
        let cache_str: StringCacheMode = build_config
            .get_as(ConfigKey::CacheStrings)?
            .unwrap_or(StringCacheMode::All);
        Ok(Self {
            validator,
            definitions,
            py_schema,
            py_config,
            title,
            hide_input_in_errors,
            validation_error_cause,
            cache_str,
            gc_snapshot: OnceLock::new(),
        })
    }

    // (small: builds the state and dispatches to the root validator; inlined so that each entry point
    // calls `CombinedValidator::validate` directly)
    #[allow(clippy::too_many_arguments, clippy::inline_always)]
    #[inline(always)]
    fn _validate<'py>(
        &self,
        py: Python<'py>,
        input: &(impl Input<'py> + ?Sized),
        input_type: InputType,
        strict: Option<bool>,
        extra_behavior: Option<ExtraBehavior>,
        from_attributes: Option<bool>,
        context: Option<&Bound<'py, PyAny>>,
        self_instance: Option<&Bound<'py, PyAny>>,
        allow_partial: PartialMode,
        by_alias: Option<bool>,
        by_name: Option<bool>,
    ) -> ValResult<Py<PyAny>> {
        let mut recursion_guard = RecursionState::default();
        let mut state = ValidationState::new(
            Extra::new(
                strict,
                extra_behavior,
                from_attributes,
                context,
                input_type,
                self.cache_str,
                by_alias,
                by_name,
            ),
            &mut recursion_guard,
            allow_partial,
            None,
            self_instance,
        );
        self.validator.validate(py, input, &mut state)
    }

    // (inlined into `validate_json`, as it is without the `fast_methods` entry point as a second caller)
    #[allow(clippy::too_many_arguments, clippy::inline_always)]
    #[inline(always)]
    fn _validate_json(
        &self,
        py: Python,
        input: &Bound<'_, PyAny>,
        json_data: &[u8],
        strict: Option<bool>,
        extra_behavior: Option<ExtraBehavior>,
        context: Option<&Bound<'_, PyAny>>,
        self_instance: Option<&Bound<'_, PyAny>>,
        allow_partial: PartialMode,
        by_alias: Option<bool>,
        by_name: Option<bool>,
    ) -> ValResult<Py<PyAny>> {
        let json_value = jiter::JsonValue::parse_with_config(json_data, true, allow_partial)
            .map_err(|e| json::map_json_err(input, e, json_data))?;
        #[allow(clippy::used_underscore_items)]
        self._validate(
            py,
            &json_value,
            InputType::Json,
            strict,
            extra_behavior,
            None,
            context,
            self_instance,
            allow_partial,
            by_alias,
            by_name,
        )
    }

    fn prepare_validation_err(&self, py: Python, error: ValError, input_type: InputType) -> PyErr {
        ValidationError::from_val_error(
            py,
            self.title.clone_ref(py),
            input_type,
            error,
            None,
            self.hide_input_in_errors,
            self.validation_error_cause,
        )
    }
}

/// Fast keyword-argument entry points of the hot methods, see `crate::fast_kwargs`.
#[cfg(not(any(PyPy, GraalPy, Py_LIMITED_API)))]
mod fast_methods {
    use pyo3::prelude::*;
    use pyo3::pybacked::PyBackedStr;
    use pyo3::types::PyBool;
    use pyo3::{Borrowed, ffi};

    use super::SchemaValidator;
    use crate::fast_kwargs::{
        Fallback, FastMethod, fast_kwargs_function, object, opt_bool, opt_object, opt_str, partial_mode,
    };

    static VALIDATE_PYTHON: FastMethod<9, 1> = FastMethod::new(
        c"validate_python",
        [
            "input",
            "strict",
            "extra",
            "from_attributes",
            "context",
            "self_instance",
            "allow_partial",
            "by_alias",
            "by_name",
        ],
    );
    static ISINSTANCE_PYTHON: FastMethod<8, 1> = FastMethod::new(
        c"isinstance_python",
        [
            "input",
            "strict",
            "extra",
            "from_attributes",
            "context",
            "self_instance",
            "by_alias",
            "by_name",
        ],
    );
    static VALIDATE_JSON: FastMethod<8, 1> = FastMethod::new(
        c"validate_json",
        [
            "input",
            "strict",
            "extra",
            "context",
            "self_instance",
            "allow_partial",
            "by_alias",
            "by_name",
        ],
    );
    static VALIDATE_ASSIGNMENT: FastMethod<9, 3> = FastMethod::new(
        c"validate_assignment",
        [
            "obj",
            "field_name",
            "field_value",
            "strict",
            "extra",
            "from_attributes",
            "context",
            "by_alias",
            "by_name",
        ],
    );

    /// # Safety
    ///
    /// `slf` must be a `SchemaValidator` instance (guaranteed by the method descriptor).
    #[inline]
    unsafe fn this<'a>(py: Python<'_>, slf: *mut ffi::PyObject) -> Borrowed<'a, '_, SchemaValidator> {
        // SAFETY: caller contract
        unsafe { Borrowed::from_ptr(py, slf).cast_unchecked() }
    }

    unsafe fn validate_python(
        py: Python<'_>,
        slf: *mut ffi::PyObject,
        args: *const *mut ffi::PyObject,
        nargs: ffi::Py_ssize_t,
        kwnames: *mut ffi::PyObject,
    ) -> PyResult<*mut ffi::PyObject> {
        // SAFETY: forwarded contract of the C call; argument pointers are borrowed for the call
        unsafe {
            VALIDATE_PYTHON.call(
                py,
                slf,
                args,
                nargs,
                kwnames,
                #[inline(always)]
                |a| {
                    let strict = opt_bool(a[1])?;
                    let extra = opt_str(py, a[2])?;
                    let from_attributes = opt_bool(a[3])?;
                    let allow_partial = partial_mode(py, a[6])?;
                    let by_alias = opt_bool(a[7])?;
                    let by_name = opt_bool(a[8])?;
                    Ok(this(py, slf)
                        .get()
                        .validate_python(
                            py,
                            &object(py, a[0]),
                            strict,
                            extra.as_deref(),
                            from_attributes,
                            opt_object(py, a[4]).as_deref(),
                            opt_object(py, a[5]).as_deref(),
                            allow_partial,
                            by_alias,
                            by_name,
                        )
                        .map(Py::into_ptr))
                },
            )
        }
    }

    unsafe fn isinstance_python(
        py: Python<'_>,
        slf: *mut ffi::PyObject,
        args: *const *mut ffi::PyObject,
        nargs: ffi::Py_ssize_t,
        kwnames: *mut ffi::PyObject,
    ) -> PyResult<*mut ffi::PyObject> {
        // SAFETY: forwarded contract of the C call; argument pointers are borrowed for the call
        unsafe {
            ISINSTANCE_PYTHON.call(
                py,
                slf,
                args,
                nargs,
                kwnames,
                #[inline(always)]
                |a| {
                    let strict = opt_bool(a[1])?;
                    let extra = opt_str(py, a[2])?;
                    let from_attributes = opt_bool(a[3])?;
                    let by_alias = opt_bool(a[6])?;
                    let by_name = opt_bool(a[7])?;
                    Ok(this(py, slf)
                        .get()
                        .isinstance_python(
                            py,
                            &object(py, a[0]),
                            strict,
                            extra.as_deref(),
                            from_attributes,
                            opt_object(py, a[4]).as_deref(),
                            opt_object(py, a[5]).as_deref(),
                            by_alias,
                            by_name,
                        )
                        .map(|r| PyBool::new(py, r).to_owned().into_ptr()))
                },
            )
        }
    }

    unsafe fn validate_json(
        py: Python<'_>,
        slf: *mut ffi::PyObject,
        args: *const *mut ffi::PyObject,
        nargs: ffi::Py_ssize_t,
        kwnames: *mut ffi::PyObject,
    ) -> PyResult<*mut ffi::PyObject> {
        // SAFETY: forwarded contract of the C call; argument pointers are borrowed for the call
        unsafe {
            VALIDATE_JSON.call(
                py,
                slf,
                args,
                nargs,
                kwnames,
                #[inline(always)]
                |a| {
                    let strict = opt_bool(a[1])?;
                    let extra = opt_str(py, a[2])?;
                    let allow_partial = partial_mode(py, a[5])?;
                    let by_alias = opt_bool(a[6])?;
                    let by_name = opt_bool(a[7])?;
                    Ok(this(py, slf)
                        .get()
                        .validate_json(
                            py,
                            &object(py, a[0]),
                            strict,
                            extra.as_deref(),
                            opt_object(py, a[3]).as_deref(),
                            opt_object(py, a[4]).as_deref(),
                            allow_partial,
                            by_alias,
                            by_name,
                        )
                        .map(Py::into_ptr))
                },
            )
        }
    }

    unsafe fn validate_assignment(
        py: Python<'_>,
        slf: *mut ffi::PyObject,
        args: *const *mut ffi::PyObject,
        nargs: ffi::Py_ssize_t,
        kwnames: *mut ffi::PyObject,
    ) -> PyResult<*mut ffi::PyObject> {
        // SAFETY: forwarded contract of the C call; argument pointers are borrowed for the call
        unsafe {
            VALIDATE_ASSIGNMENT.call(
                py,
                slf,
                args,
                nargs,
                kwnames,
                #[inline(always)]
                |a| {
                    // (`PyBackedStr` extraction: a `str` instance whose UTF-8 form can be taken)
                    let field_name = opt_str(py, a[1])?.ok_or(Fallback)?;
                    let field_name = PyBackedStr::try_from(field_name.to_owned()).map_err(|_| Fallback)?;
                    let strict = opt_bool(a[3])?;
                    let extra = opt_str(py, a[4])?;
                    let from_attributes = opt_bool(a[5])?;
                    let by_alias = opt_bool(a[7])?;
                    let by_name = opt_bool(a[8])?;
                    Ok(this(py, slf)
                        .get()
                        .validate_assignment(
                            py,
                            object(py, a[0]).to_owned(),
                            field_name,
                            object(py, a[2]).to_owned(),
                            strict,
                            extra.as_deref(),
                            from_attributes,
                            opt_object(py, a[6]).as_deref(),
                            by_alias,
                            by_name,
                        )
                        .map(Py::into_ptr))
                },
            )
        }
    }

    /// Install the fast entry points over the pyo3 generated methods of the class.
    pub fn install(py: Python<'_>) -> PyResult<()> {
        let cls = py.get_type::<SchemaValidator>();
        VALIDATE_PYTHON.install(&cls, fast_kwargs_function!(validate_python))?;
        ISINSTANCE_PYTHON.install(&cls, fast_kwargs_function!(isinstance_python))?;
        VALIDATE_JSON.install(&cls, fast_kwargs_function!(validate_json))?;
        VALIDATE_ASSIGNMENT.install(&cls, fast_kwargs_function!(validate_assignment))?;
        Ok(())
    }
}

#[cfg(not(any(PyPy, GraalPy, Py_LIMITED_API)))]
pub use fast_methods::install as install_fast_methods;

pub trait BuildValidator: Sized {
    const EXPECTED_TYPE: &'static str;

    /// Build a new validator from the schema, the return type is a trait to provide a way for validators
    /// to return other validators, see `string.rs`, `int.rs`, `float.rs` and `function.rs` for examples
    fn build(
        schema: &Bound<'_, PyDict>,
        config: Option<&Bound<'_, PyDict>>,
        definitions: &mut DefinitionsBuilder<Arc<CombinedValidator>>,
    ) -> PyResult<Arc<CombinedValidator>>;
}

pub fn build_validator(
    schema: &Bound<'_, PyAny>,
    config: Option<&Bound<'_, PyDict>>,
    definitions: &mut DefinitionsBuilder<Arc<CombinedValidator>>,
) -> PyResult<Arc<CombinedValidator>> {
    // Read use_prebuilt from the definitions builder - this ensures all nested
    // validators respect the same setting as the top-level build
    let use_prebuilt = definitions.use_prebuilt();
    build_validator_inner(schema, config, definitions, use_prebuilt)
}

fn build_validator_inner(
    schema: &Bound<'_, PyAny>,
    config: Option<&Bound<'_, PyDict>>,
    definitions: &mut DefinitionsBuilder<Arc<CombinedValidator>>,
    use_prebuilt: bool,
) -> PyResult<Arc<CombinedValidator>> {
    let dict = schema.cast::<PyDict>()?;
    let py = schema.py();
    let keys = SchemaKeys::new(dict);
    let type_: Bound<'_, PyString> = keys.get_as_req(intern!(py, "type"))?;
    let type_ = type_.to_str()?;

    // if we have a SchemaValidator on the type already, use it
    if use_prebuilt && let Ok(Some(prebuilt_validator)) = prebuilt::PrebuiltValidator::try_get_from_schema(type_, dict)
    {
        return Ok(Arc::new(prebuilt_validator));
    }

    // macro to build the match statement for validator selection
    macro_rules! validator_match {
        ($type:ident, $dict:ident, $config:ident, $definitions:ident, $($validator:path,)+) => {
            match $type {
                $(
                    <$validator>::EXPECTED_TYPE => {
                        $definitions.dispatch(keys, |definitions| <$validator>::build($dict, $config, definitions))
                    },
                )+
                "invalid" => return Err(invalid_schema_type()),
                _ => return Err(unknown_schema_type($type)),
            }
        };
    }

    let result = validator_match!(
        type_,
        dict,
        config,
        definitions,
        // typed dict e.g. heterogeneous dicts or simply a model
        typed_dict::TypedDictValidator,
        // unions
        union::UnionValidator,
        union::TaggedUnionValidator,
        // nullables
        nullable::NullableValidator,
        // model classes
        model::ModelValidator,
        model_fields::ModelFieldsValidator,
        // dataclasses
        dataclass::DataclassArgsValidator,
        dataclass::DataclassValidator,
        // strings
        string::StrValidator,
        // integers
        int::IntValidator,
        // boolean
        bool::BoolValidator,
        // floats
        float::FloatBuilder,
        // decimals
        decimal::DecimalValidator,
        // fractions
        fraction::FractionValidator,
        // tuples
        tuple::TupleValidator,
        // list/arrays
        list::ListValidator,
        // sets - unique lists
        set::SetValidator,
        // dicts/objects (recursive)
        dict::DictValidator,
        // None/null
        none::NoneValidator,
        // functions - before, after, plain & wrap
        function::FunctionAfterValidator,
        function::FunctionBeforeValidator,
        function::FunctionPlainValidator,
        function::FunctionWrapValidator,
        // function call - validation around a function call
        call::CallValidator,
        // literals
        literal::LiteralValidator,
        // missing sentinel
        missing_sentinel::MissingSentinelValidator,
        // ellipsis
        ellipsis::EllipsisValidator,
        // enums
        enum_::BuildEnumValidator,
        // any
        any::AnyValidator,
        // bytes
        bytes::BytesValidator,
        // dates
        date::DateValidator,
        // times
        time::TimeValidator,
        // datetimes
        datetime::DateTimeValidator,
        // frozensets
        frozenset::FrozenSetValidator,
        // timedelta
        timedelta::TimeDeltaValidator,
        // introspection types
        is_instance::IsInstanceValidator,
        is_subclass::IsSubclassValidator,
        callable::CallableValidator,
        // arguments
        arguments::ArgumentsValidator,
        arguments_v3::ArgumentsV3Validator,
        // default value
        with_default::WithDefaultValidator,
        // chain validators
        chain::ChainValidator,
        // lax or strict
        lax_or_strict::LaxOrStrictValidator,
        // json or python
        json_or_python::JsonOrPython,
        // generator validators
        generator::GeneratorValidator,
        // custom error
        custom_error::CustomErrorValidator,
        // json data
        json::JsonValidator,
        // url types
        url::UrlValidator,
        url::MultiHostUrlValidator,
        // uuid types
        uuid::UuidValidator,
        // recursive (self-referencing) models
        definitions::DefinitionRefValidator,
        definitions::DefinitionsValidatorBuilder,
        complex::ComplexValidator,
    );

    result.map_err(|e| failed_to_build_validator(type_, e))
}

#[cold]
fn failed_to_build_validator(val_type: &str, err: PyErr) -> PyErr {
    py_schema_error_type!("Error building \"{val_type}\" validator:\n  {err}")
}

#[cold]
fn invalid_schema_type() -> PyErr {
    py_schema_error_type!("Cannot construct schema with `InvalidSchema` member.")
}

#[cold]
fn unknown_schema_type(val_type: &str) -> PyErr {
    py_schema_error_type!("Unknown schema type: \"{val_type}\"")
}

/// Constants for a validation process
#[derive(Debug, Clone)]
pub struct Extra<'a, 'py> {
    /// Validation mode
    pub input_type: InputType,
    /// whether we're in strict or lax mode
    pub strict: Option<bool>,
    /// Whether to ignore, allow, or forbid extra data during model validation
    #[allow(clippy::struct_field_names)]
    pub extra_behavior: Option<ExtraBehavior>,
    /// Validation time setting of `from_attributes`
    pub from_attributes: Option<bool>,
    /// context used in validator functions
    pub context: Option<&'a Bound<'py, PyAny>>,
    /// Whether to use a cache of short strings to accelerate python string construction
    cache_str: StringCacheMode,
    /// Whether to use the field's alias to match the input data to an attribute.
    by_alias: Option<bool>,
    /// Whether to use the field's name to match the input data to an attribute.
    by_name: Option<bool>,
}

impl<'a, 'py> Extra<'a, 'py> {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        strict: Option<bool>,
        extra_behavior: Option<ExtraBehavior>,
        from_attributes: Option<bool>,
        context: Option<&'a Bound<'py, PyAny>>,
        input_type: InputType,
        cache_str: StringCacheMode,
        by_alias: Option<bool>,
        by_name: Option<bool>,
    ) -> Self {
        Extra {
            input_type,
            strict,
            extra_behavior,
            from_attributes,
            context,
            cache_str,
            by_alias,
            by_name,
        }
    }
}

#[derive(Debug)]
#[enum_dispatch(PyGcTraverse)]
pub enum CombinedValidator {
    // typed dict e.g. heterogeneous dicts or simply a model
    TypedDict(typed_dict::TypedDictValidator),
    // unions
    Union(union::UnionValidator),
    TaggedUnion(Box<union::TaggedUnionValidator>),
    // nullables
    Nullable(nullable::NullableValidator),
    // create new model classes
    Model(model::ModelValidator),
    ModelFields(model_fields::ModelFieldsValidator),
    // dataclasses
    DataclassArgs(dataclass::DataclassArgsValidator),
    Dataclass(dataclass::DataclassValidator),
    // strings
    Str(string::StrValidator),
    StrConstrained(string::StrConstrainedValidator),
    // integers
    Int(int::IntValidator),
    ConstrainedInt(Box<int::ConstrainedIntValidator>),
    // booleans
    Bool(bool::BoolValidator),
    // floats
    Float(float::FloatValidator),
    ConstrainedFloat(float::ConstrainedFloatValidator),
    // decimals
    Decimal(decimal::DecimalValidator),
    // fractions
    Fraction(fraction::FractionValidator),
    // lists
    List(list::ListValidator),
    // sets - unique lists
    Set(set::SetValidator),
    // tuples
    Tuple(tuple::TupleValidator),
    // dicts/objects (recursive)
    Dict(dict::DictValidator),
    // None/null
    None(none::NoneValidator),
    // functions
    FunctionBefore(function::FunctionBeforeValidator),
    FunctionAfter(function::FunctionAfterValidator),
    FunctionPlain(function::FunctionPlainValidator),
    FunctionWrap(function::FunctionWrapValidator),
    // function call - validation around a function call
    FunctionCall(call::CallValidator),
    // literals
    Literal(literal::LiteralValidator),
    // Missing sentinel
    MissingSentinel(missing_sentinel::MissingSentinelValidator),
    // Ellipsis
    Ellipsis(ellipsis::EllipsisValidator),
    // enums
    IntEnum(enum_::EnumValidator<enum_::IntEnumValidator>),
    StrEnum(enum_::EnumValidator<enum_::StrEnumValidator>),
    FloatEnum(enum_::EnumValidator<enum_::FloatEnumValidator>),
    PlainEnum(enum_::EnumValidator<enum_::PlainEnumValidator>),
    // any
    Any(any::AnyValidator),
    // bytes
    Bytes(bytes::BytesValidator),
    ConstrainedBytes(bytes::BytesConstrainedValidator),
    // dates
    Date(date::DateValidator),
    // times
    Time(time::TimeValidator),
    // datetimes
    Datetime(datetime::DateTimeValidator),
    // frozensets
    FrozenSet(frozenset::FrozenSetValidator),
    // timedelta
    Timedelta(timedelta::TimeDeltaValidator),
    // introspection types
    IsInstance(is_instance::IsInstanceValidator),
    IsSubclass(is_subclass::IsSubclassValidator),
    Callable(callable::CallableValidator),
    // arguments
    Arguments(arguments::ArgumentsValidator),
    ArgumentsV3(arguments_v3::ArgumentsV3Validator),
    // default value
    WithDefault(with_default::WithDefaultValidator),
    // chain validators
    Chain(chain::ChainValidator),
    // lax or strict
    LaxOrStrict(lax_or_strict::LaxOrStrictValidator),
    // generator validators
    Generator(generator::GeneratorValidator),
    // custom error
    CustomError(custom_error::CustomErrorValidator),
    // json data
    Json(json::JsonValidator),
    // url types
    Url(Box<url::UrlValidator>),
    MultiHostUrl(Box<url::MultiHostUrlValidator>),
    // uuid types
    Uuid(uuid::UuidValidator),
    // reference to definition, useful for recursive (self-referencing) models
    DefinitionRef(definitions::DefinitionRefValidator),
    // input dependent
    JsonOrPython(json_or_python::JsonOrPython),
    Complex(complex::ComplexValidator),
    // uses a reference to an existing SchemaValidator to reduce memory usage
    Prebuilt(prebuilt::PrebuiltValidator),
}

/// Book-keeping for `Validator::is_inert()` over recursive schemas: the definitions currently being looked through.
#[derive(Default)]
pub struct InertVisit {
    definitions: smallvec::SmallVec<[usize; 8]>,
}

impl InertVisit {
    /// Looks through the definition `definition_id` with `f`, assuming it inert if it is already being looked through
    /// (a cycle can't make a validation less inert than its members).
    pub fn through_definition(&mut self, definition_id: usize, f: impl FnOnce(&mut Self) -> bool) -> bool {
        if self.definitions.contains(&definition_id) {
            return true;
        }
        self.definitions.push(definition_id);
        let inert = f(self);
        self.definitions.pop();
        inert
    }

    /// Whether a result obtained now is unconditional (see `Validator::is_inert()`), i.e. can be cached.
    pub fn is_definitive(&self) -> bool {
        self.definitions.is_empty()
    }
}

/// Whether all of these validators are inert (see `Validator::is_inert()`).
pub fn all_inert<'a>(validators: impl IntoIterator<Item = &'a Arc<CombinedValidator>>, visit: &mut InertVisit) -> bool {
    validators.into_iter().all(|v| v.is_inert(visit))
}

impl CombinedValidator {
    /// Whether `default_value()` is known to always be `Ok(None)` ("no default: a missing field is an error"): the
    /// case of every validator but `WithDefaultValidator` -- the only one having defaults -- and the ones delegating
    /// `default_value()` to another validator (`DefinitionRefValidator`).
    pub fn never_has_default(&self) -> bool {
        !matches!(self, Self::WithDefault(_) | Self::DefinitionRef(_))
    }
}

/// This trait must be implemented by all validators, it allows various validators to be accessed consistently,
/// validators defined in `build_validator` also need `EXPECTED_TYPE` as a const, but that can't be part of the trait
#[enum_dispatch(CombinedValidator)]
pub trait Validator: Send + Sync + Debug {
    /// Do the actual validation for this schema/type
    fn validate<'py>(
        &self,
        py: Python<'py>,
        input: &(impl Input<'py> + ?Sized),
        state: &mut ValidationState<'_, 'py>,
    ) -> ValResult<Py<PyAny>>;

    /// Get a default value, currently only used by `WithDefaultValidator`
    fn default_value<'py>(
        &self,
        _py: Python<'py>,
        _outer_loc: Option<impl Into<LocItem>>,
        _state: &mut ValidationState<'_, 'py>,
    ) -> ValResult<Option<Py<PyAny>>> {
        Ok(None)
    }

    /// Whether a validation by this validator -- whatever the input and the outcome -- never calls back into Python
    /// code supplied through the schema: validator functions, default factories, class instantiation and its hooks
    /// (`__new__`, `__init__`, `__post_init__`, `model_post_init`, `__del__`), `isinstance()` hooks, enum classes...
    /// so that not doing a validation whose failure is known in advance (see `quick_reject()`) is unobservable.
    ///
    /// Conservative: `false` unless established. `visit` keeps track of the (possibly recursive) definitions being
    /// looked through: a result obtained while it is not empty rests on assumptions about them and must not be cached.
    fn is_inert(&self, _visit: &mut InertVisit) -> bool {
        false
    }

    /// Union member pre-selection: `true` if it is certain -- from a look at `input` alone, running no Python code --
    /// that `self.validate(py, input, state)` would fail with line errors, and that doing that validation would have
    /// no effect observable from Python (it `is_inert()`). `state` is then left as that failed validation would have
    /// left it (up to `exactness`, which only matters for successes); otherwise (`false`: "can't tell"), untouched.
    fn quick_reject<'py>(&self, _input: &(impl Input<'py> + ?Sized), _state: &mut ValidationState<'_, 'py>) -> bool {
        false
    }

    /// Whether `quick_reject()` may ever return `true` (implemented along with it), for callers to spare the call.
    fn may_quick_reject(&self) -> bool {
        false
    }

    /// For a union's `TagIndex`: the model validator this one's `quick_reject()` is that of, if any.
    fn tag_model(&self) -> Option<&model::ModelValidator> {
        None
    }

    /// Whether a validation by this validator may add to `state.fields_set_count` (as those of models, dataclasses
    /// and typed dicts do, wherever nested). Conservative: `true` unless established.
    fn adds_fields_set(&self) -> bool {
        true
    }

    /// Validate assignment to a field of a model
    #[allow(clippy::too_many_arguments)]
    fn validate_assignment<'py>(
        &self,
        _py: Python<'py>,
        _obj: &Bound<'py, PyAny>,
        _field_name: &PyBackedStr,
        _field_value: &Bound<'py, PyAny>,
        _state: &mut ValidationState<'_, 'py>,
    ) -> ValResult<Py<PyAny>> {
        let py_err = PyTypeError::new_err(format!("validate_assignment is not supported for {}", self.get_name()));
        Err(py_err.into())
    }

    /// `get_name` generally returns `Self::EXPECTED_TYPE` or some other clear identifier of the validator
    /// this is used in the error location in unions, and in the top level message in `ValidationError`
    fn get_name(&self) -> &str;
}

/// Rarely-used validators which are much larger than the rest are stored boxed in `CombinedValidator`,
/// so that they don't inflate the size of *every* validator node. Delegate straight through to the inner
/// validator so that `enum_dispatch` can treat `Box<V>` as a variant type.
impl<T: Validator> Validator for Box<T> {
    fn validate<'py>(
        &self,
        py: Python<'py>,
        input: &(impl Input<'py> + ?Sized),
        state: &mut ValidationState<'_, 'py>,
    ) -> ValResult<Py<PyAny>> {
        (**self).validate(py, input, state)
    }

    fn default_value<'py>(
        &self,
        py: Python<'py>,
        outer_loc: Option<impl Into<LocItem>>,
        state: &mut ValidationState<'_, 'py>,
    ) -> ValResult<Option<Py<PyAny>>> {
        (**self).default_value(py, outer_loc, state)
    }

    fn is_inert(&self, visit: &mut InertVisit) -> bool {
        (**self).is_inert(visit)
    }

    fn quick_reject<'py>(&self, input: &(impl Input<'py> + ?Sized), state: &mut ValidationState<'_, 'py>) -> bool {
        (**self).quick_reject(input, state)
    }

    fn may_quick_reject(&self) -> bool {
        (**self).may_quick_reject()
    }

    fn tag_model(&self) -> Option<&model::ModelValidator> {
        (**self).tag_model()
    }

    fn adds_fields_set(&self) -> bool {
        (**self).adds_fields_set()
    }

    fn validate_assignment<'py>(
        &self,
        py: Python<'py>,
        obj: &Bound<'py, PyAny>,
        field_name: &PyBackedStr,
        field_value: &Bound<'py, PyAny>,
        state: &mut ValidationState<'_, 'py>,
    ) -> ValResult<Py<PyAny>> {
        (**self).validate_assignment(py, obj, field_name, field_value, state)
    }

    fn get_name(&self) -> &str {
        (**self).get_name()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `CombinedValidator` is instantiated once per node of every schema, so its size is multiplied
    /// across every model in an application. Rarely-used variants which are much larger than the rest
    /// are boxed to keep this down — if this assertion fails, box the offending variant rather than
    /// raising the limit.
    #[test]
    fn combined_validator_size() {
        assert!(
            std::mem::size_of::<CombinedValidator>() <= 144,
            "CombinedValidator grew to {} bytes",
            std::mem::size_of::<CombinedValidator>()
        );
    }
}
