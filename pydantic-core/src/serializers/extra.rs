use std::cell::Cell;
use std::convert::Infallible;
use std::ffi::CString;
use std::fmt;
use std::ops::{Deref, DerefMut};
use std::string::ToString;

use pyo3::exceptions::{PyTypeError, PyUserWarning, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyString};
use pyo3::{PyTypeInfo, intern};

use serde::ser::Error;

use super::config::SerializationConfig;
use super::errors::{PydanticSerializationUnexpectedValue, UNEXPECTED_TYPE_SER_MARKER};
use super::ob_type::ObTypeLookup;
use crate::PydanticSerializationError;
use crate::recursion_guard::ContainsRecursionState;
use crate::recursion_guard::RecursionError;
use crate::recursion_guard::RecursionGuard;
use crate::recursion_guard::RecursionState;

pub(crate) struct SerializationState<'py> {
    pub warnings: CollectWarnings,
    pub rec_guard: RecursionState,
    pub config: SerializationConfig,
    /// The model currently being serialized, if any
    pub model: Option<Bound<'py, PyAny>>,
    /// The name of the field currently being serialized, if any
    field_name: Option<Bound<'py, PyString>>,
    /// Inside unions, checks are applied to attempt to select a preferred branch
    pub check: SerCheck,
    pub include_exclude: IncludeExclude<'py>,
    /// Global settings for the serialization process
    pub extra: Extra<'py>,
    /// JSON output currently being written, in a form that a fragment can be written for on the side (see
    /// `JsonTrial`), if so
    pub json_form: JsonForm,
    /// State of the JSON trials (of union choices) currently underway, see there
    pub json_trial: JsonTrial,
}

/// The kind of JSON output being written by `to_json` & co.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) enum JsonForm {
    /// none, or one that a separately written fragment couldn't simply be pasted into (indented output)
    #[default]
    Off,
    /// compact
    Compact,
    /// compact, non-ASCII escaped
    EscapeNonAscii,
}

/// Union choices that only accept direct instances of one class get to write such a value out as JSON on the
/// side first - a *trial*, taken over verbatim if it completes - rather than being tried in Python mode (for
/// the outcome to then be written out by inference). A trial is called off the moment it would run any user
/// code (a serializer function, a computed field, a `fallback`, ...), and doesn't count if it fails otherwise:
/// the choice is then tried the established way, as if nothing had happened (nothing observable has).
#[derive(Debug, Default)]
pub(crate) struct JsonTrial {
    /// nesting depth of the trials underway (a choice under trial can hold unions of its own)
    depth: u32,
    /// whether the innermost trial has been called off
    called_off: Cell<bool>,
    /// the buffer trials are written to (taken out while in use)
    pub scratch: Vec<u8>,
}

impl JsonTrial {
    pub fn active(&self) -> bool {
        self.depth != 0
    }

    /// Enters a trial; hands back what to pass `leave()`.
    pub fn enter(&mut self) -> bool {
        self.depth += 1;
        self.called_off.replace(false)
    }

    /// Leaves the innermost trial; whether it was called off.
    pub fn leave(&mut self, outer_called_off: bool) -> bool {
        self.depth -= 1;
        self.called_off.replace(outer_called_off)
    }

    /// Calls the innermost trial off; the error to propagate for that.
    #[cold]
    fn call_off(&self) -> PyErr {
        self.called_off.set(true);
        PydanticSerializationError::new_err(JSON_TRIAL_CALLED_OFF)
    }
}

/// The message of the (internal, never surfacing) error by which a JSON trial is called off
pub(crate) const JSON_TRIAL_CALLED_OFF: &str = "__PydanticSerializer_JsonTrialCalledOff__";

/// Values of include/exclude parameters passed to serialization functions
#[derive(Clone)]
pub(crate) struct IncludeExclude<'py> {
    pub include: Option<Bound<'py, PyAny>>,
    pub exclude: Option<Bound<'py, PyAny>>,
}

impl<'py> IncludeExclude<'py> {
    pub fn new(include: Option<Bound<'py, PyAny>>, exclude: Option<Bound<'py, PyAny>>) -> Self {
        Self { include, exclude }
    }

    pub fn empty() -> Self {
        Self {
            include: None,
            exclude: None,
        }
    }
}

impl<'py> SerializationState<'py> {
    pub fn new(
        config: SerializationConfig,
        warnings_mode: WarningsMode,
        include: Option<Bound<'py, PyAny>>,
        exclude: Option<Bound<'py, PyAny>>,
        extra: Extra<'py>,
    ) -> PyResult<Self> {
        let warnings = CollectWarnings::new(warnings_mode);
        let rec_guard = RecursionState::default();
        Ok(Self {
            warnings,
            rec_guard,
            config,
            model: None,
            field_name: None,
            check: SerCheck::None,
            include_exclude: IncludeExclude { include, exclude },
            extra,
            json_form: JsonForm::Off,
            json_trial: JsonTrial::default(),
        })
    }

    #[inline]
    pub fn py(&self) -> Python<'py> {
        self.extra.py
    }

    /// To be called ahead of running any user code: inside a JSON trial (see there) that doesn't happen, the
    /// trial is called off instead - by the error this gives then, which is to be propagated.
    #[inline]
    pub fn user_code_ahead(&self) -> PyResult<()> {
        if self.json_trial.active() {
            Err(self.json_trial.call_off())
        } else {
            Ok(())
        }
    }
}

impl SerializationState<'_> {
    pub fn recursion_guard(
        &mut self,
        value: &Bound<'_, PyAny>,
        def_ref_id: usize,
    ) -> PyResult<RecursionGuard<'_, Self>> {
        RecursionGuard::new(self, value.as_ptr() as usize, def_ref_id).map_err(|e| match e {
            RecursionError::Depth => Self::depth_error(),
            RecursionError::Cyclic => PyValueError::new_err("Circular reference detected (id repeated)"),
        })
    }

    /// The error `recursion_guard` reports when the depth limit is exceeded
    pub fn depth_error() -> PyErr {
        PyValueError::new_err("Circular reference detected (depth exceeded)")
    }

    pub fn warn_fallback_py(&mut self, field_type: &str, value: &Bound<'_, PyAny>) -> PyResult<()> {
        self.warnings
            .on_fallback_py(field_type, value, self.field_name.as_ref(), self.check)
    }

    pub fn warn_fallback_ser<S: serde::ser::Serializer>(
        &mut self,
        field_type: &str,
        value: &Bound<'_, PyAny>,
    ) -> Result<(), S::Error> {
        self.warnings
            .on_fallback_ser::<S>(field_type, value, self.field_name.as_ref(), self.check)
    }

    pub fn final_check(&self, py: Python) -> PyResult<()> {
        self.warnings.final_check(py)
    }
}

impl<'py> SerializationState<'py> {
    /// Temporarily rebinds a field of the state by calling `projector` to get a mutable reference to the field,
    /// and setting that field to `value`.
    ///
    /// When `ScopedSetState` drops, the field is restored to its original value.
    pub fn scoped_set<'state, P, T>(&'state mut self, projector: P, new_value: T) -> ScopedSetState<'state, 'py, P, T>
    where
        P: for<'p> Fn(&'p mut Self) -> &'p mut T,
    {
        let value = std::mem::replace((projector)(self), new_value);
        ScopedSetState {
            state: self,
            projector,
            value,
        }
    }

    pub fn scoped_set_field_name(&mut self, new_value: Option<Bound<'py, PyString>>) -> ScopedFieldNameState<'_, 'py> {
        self.scoped_set(Self::field_name_mut, new_value)
    }

    pub fn scoped_include_exclude<'scope>(
        &'scope mut self,
        next_include_exclude: IncludeExclude<'py>,
    ) -> ScopedIncludeExcludeState<'scope, 'py> {
        self.scoped_set(Self::include_exclude_mut, next_include_exclude)
    }

    pub fn field_name(&self) -> Option<&Bound<'py, PyString>> {
        self.field_name.as_ref()
    }

    pub fn include(&self) -> Option<&Bound<'py, PyAny>> {
        self.include_exclude.include.as_ref()
    }

    pub fn exclude(&self) -> Option<&Bound<'py, PyAny>> {
        self.include_exclude.exclude.as_ref()
    }

    pub fn serialize_infer<'slf>(
        &'slf mut self,
        value: &'slf Bound<'py, PyAny>,
    ) -> super::infer::SerializeInfer<'slf, 'py> {
        super::infer::SerializeInfer::new(value, self)
    }

    fn field_name_mut(&mut self) -> &mut Option<Bound<'py, PyString>> {
        &mut self.field_name
    }

    /// A scope over the serialization of a run of fields, each of which sets the field name and the include /
    /// exclude of the state (`FieldsScope::enter_field`) without scoping them individually: both are put back
    /// as they were when the scope ends.
    pub fn scoped_fields(&mut self) -> FieldsScope<'_, 'py> {
        FieldsScope {
            field_name: self.field_name.clone(),
            include_exclude: self.include_exclude.clone(),
            state: self,
        }
    }

    fn include_exclude_mut(&mut self) -> &mut IncludeExclude<'py> {
        &mut self.include_exclude
    }
}

/// Constants for a serialization process
#[derive(Clone)]
pub(crate) struct Extra<'py> {
    pub py: Python<'py>,
    pub mode: SerMode,
    pub ob_type_lookup: &'static ObTypeLookup,
    pub by_alias: Option<bool>,
    pub exclude_unset: bool,
    pub exclude_defaults: bool,
    pub exclude_none: bool,
    pub exclude_computed_fields: bool,
    pub round_trip: bool,
    pub serialize_unknown: bool,
    pub fallback: Option<Bound<'py, PyAny>>,
    pub serialize_as_any: bool,
    /// Whether `polymorphic_serialization` is globally enabled / disabled for this serialization process
    pub polymorphic_serialization: Option<bool>,
    pub context: Option<Bound<'py, PyAny>>,
}

impl<'py> Extra<'py> {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        py: Python<'py>,
        mode: SerMode,
        by_alias: Option<bool>,
        exclude_unset: bool,
        exclude_defaults: bool,
        exclude_none: bool,
        exclude_computed_fields: bool,
        round_trip: bool,
        serialize_unknown: bool,
        fallback: Option<Bound<'py, PyAny>>,
        serialize_as_any: bool,
        polymorphic_serialization: Option<bool>,
        context: Option<Bound<'py, PyAny>>,
    ) -> Self {
        Self {
            py,
            mode,
            ob_type_lookup: ObTypeLookup::cached(py),
            by_alias,
            exclude_unset,
            exclude_defaults,
            exclude_none,
            exclude_computed_fields,
            round_trip,
            serialize_unknown,
            fallback,
            serialize_as_any,
            polymorphic_serialization,
            context,
        }
    }

    pub fn serialize_by_alias_or(&self, serialize_by_alias: Option<bool>) -> bool {
        self.by_alias.or(serialize_by_alias).unwrap_or(false)
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum SerCheck {
    // no checks, used everywhere except in union choices
    None,
    // strict means subclasses are not allowed
    Strict,
    // check but allow subclasses
    Lax,
}

impl SerCheck {
    pub fn enabled(self) -> bool {
        self != SerCheck::None
    }
}

#[derive(Clone)]
pub(crate) struct ExtraOwned {
    mode: SerMode,
    warnings: CollectWarnings,
    by_alias: Option<bool>,
    exclude_unset: bool,
    exclude_defaults: bool,
    exclude_none: bool,
    exclude_computed_fields: bool,
    round_trip: bool,
    config: SerializationConfig,
    rec_guard: RecursionState,
    check: SerCheck,
    pub model: Option<Py<PyAny>>,
    field_name: Option<Py<PyString>>,
    serialize_unknown: bool,
    pub fallback: Option<Py<PyAny>>,
    serialize_as_any: bool,
    polymorphic_serialization: Option<bool>,
    pub context: Option<Py<PyAny>>,
    include: Option<Py<PyAny>>,
    exclude: Option<Py<PyAny>>,
}

impl_py_gc_traverse!(ExtraOwned {
    model,
    fallback,
    context,
    include,
    exclude,
});

impl ExtraOwned {
    pub fn new(state: &SerializationState<'_>) -> Self {
        let extra = &state.extra;
        Self {
            mode: extra.mode.clone(),
            warnings: state.warnings.clone(),
            by_alias: extra.by_alias,
            exclude_unset: extra.exclude_unset,
            exclude_defaults: extra.exclude_defaults,
            exclude_none: extra.exclude_none,
            exclude_computed_fields: extra.exclude_computed_fields,
            round_trip: extra.round_trip,
            config: state.config,
            rec_guard: state.rec_guard.clone(),
            check: state.check,
            model: state.model.as_ref().map(|model| model.clone().into()),
            field_name: state.field_name.as_ref().map(|name| name.clone().into()),
            serialize_unknown: extra.serialize_unknown,
            fallback: extra.fallback.clone().map(Bound::unbind),
            serialize_as_any: extra.serialize_as_any,
            context: extra.context.clone().map(Bound::unbind),
            polymorphic_serialization: extra.polymorphic_serialization,
            include: state.include().map(|m| m.clone().into()),
            exclude: state.exclude().map(|m| m.clone().into()),
        }
    }

    pub fn to_extra<'py>(&self, py: Python<'py>) -> Extra<'py> {
        Extra {
            py,
            mode: self.mode.clone(),
            ob_type_lookup: ObTypeLookup::cached(py),
            by_alias: self.by_alias,
            exclude_unset: self.exclude_unset,
            exclude_defaults: self.exclude_defaults,
            exclude_none: self.exclude_none,
            exclude_computed_fields: self.exclude_computed_fields,
            round_trip: self.round_trip,
            serialize_unknown: self.serialize_unknown,
            fallback: self.fallback.as_ref().map(|m| m.bind(py).clone()),
            serialize_as_any: self.serialize_as_any,
            context: self.context.as_ref().map(|m| m.bind(py).clone()),
            polymorphic_serialization: self.polymorphic_serialization,
        }
    }

    pub fn to_state<'py>(&self, py: Python<'py>) -> SerializationState<'py> {
        let extra = self.to_extra(py);
        SerializationState {
            warnings: self.warnings.clone(),
            rec_guard: self.rec_guard.clone(),
            config: self.config,
            model: self.model.as_ref().map(|m| m.bind(py).clone()),
            field_name: self.field_name.as_ref().map(|name| name.bind(py).clone()),
            check: self.check,
            include_exclude: IncludeExclude {
                include: self.include.as_ref().map(|m| m.bind(py).clone()),
                exclude: self.exclude.as_ref().map(|m| m.bind(py).clone()),
            },
            json_form: JsonForm::Off,
            json_trial: JsonTrial::default(),
            extra,
        }
    }
}

#[derive(Clone)]
#[cfg_attr(debug_assertions, derive(Debug))]
pub(crate) enum SerMode {
    Python,
    Json,
    Other(String),
}

impl fmt::Display for SerMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            SerMode::Python => write!(f, "python"),
            SerMode::Json => write!(f, "json"),
            SerMode::Other(s) => write!(f, "{s}"),
        }
    }
}

impl SerMode {
    pub fn is_json(&self) -> bool {
        matches!(self, SerMode::Json)
    }
}

impl From<Option<&str>> for SerMode {
    fn from(s: Option<&str>) -> Self {
        match s {
            Some("json") => SerMode::Json,
            Some("python") | None => SerMode::Python,
            Some(other) => SerMode::Other(other.to_string()),
        }
    }
}

impl<'py> IntoPyObject<'py> for &'_ SerMode {
    type Target = PyString;
    type Output = Bound<'py, PyString>;
    type Error = Infallible;

    fn into_pyobject(self, py: Python<'py>) -> Result<Self::Output, Self::Error> {
        match self {
            SerMode::Python => Ok(intern!(py, "python").clone()),
            SerMode::Json => Ok(intern!(py, "json").clone()),
            SerMode::Other(s) => Ok(PyString::new(py, s)),
        }
    }
}

#[derive(Debug, Clone, Copy, Eq, PartialEq)]
pub enum WarningsMode {
    None,
    Warn,
    Error,
}

impl FromPyObject<'_, '_> for WarningsMode {
    type Error = PyErr;
    fn extract(ob: Borrowed<'_, '_, PyAny>) -> PyResult<WarningsMode> {
        if let Ok(bool_mode) = ob.cast::<PyBool>() {
            Ok(bool_mode.is_true().into())
        } else if let Ok(str_mode) = ob.extract::<&str>() {
            match str_mode {
                "none" => Ok(Self::None),
                "warn" => Ok(Self::Warn),
                "error" => Ok(Self::Error),
                _ => Err(PyValueError::new_err(
                    "Invalid warnings parameter, should be `'none'`, `'warn'`, `'error'` or a `bool`",
                )),
            }
        } else {
            Err(PyTypeError::new_err(
                "Invalid warnings parameter, should be `'none'`, `'warn'`, `'error'` or a `bool`",
            ))
        }
    }
}

impl From<bool> for WarningsMode {
    fn from(mode: bool) -> Self {
        if mode { Self::Warn } else { Self::None }
    }
}

#[cfg_attr(debug_assertions, derive(Debug))]
#[derive(Clone)]
pub(crate) struct CollectWarnings {
    mode: WarningsMode,
    warnings: Vec<PydanticSerializationUnexpectedValue>,
}

impl CollectWarnings {
    pub(crate) fn new(mode: WarningsMode) -> Self {
        Self {
            mode,
            warnings: Vec::new(),
        }
    }

    /// The number of warnings collected so far ...
    pub fn len(&self) -> usize {
        self.warnings.len()
    }

    /// ... to get back to.
    pub fn truncate(&mut self, len: usize) {
        self.warnings.truncate(len);
    }

    pub fn register_warning(&mut self, warning: PydanticSerializationUnexpectedValue) {
        if self.mode != WarningsMode::None {
            self.warnings.push(warning);
        }
    }

    fn on_fallback_py(
        &mut self,
        field_type: &str,
        value: &Bound<'_, PyAny>,
        field_name: Option<&Bound<'_, PyString>>,
        check: SerCheck,
    ) -> PyResult<()> {
        // special case for None as it's very common e.g. as a default value
        if value.is_none() {
            Ok(())
        } else if check.enabled() {
            Err(PydanticSerializationUnexpectedValue::new_from_parts(
                field_name.map(|name| name.clone().unbind()),
                Some(field_type.to_string()),
                Some(value.clone().unbind()),
            )
            .to_py_err())
        } else {
            self.fallback_warning(field_name, field_type, value);
            Ok(())
        }
    }

    pub fn on_fallback_ser<S: serde::ser::Serializer>(
        &mut self,
        field_type: &str,
        value: &Bound<'_, PyAny>,
        field_name: Option<&Bound<'_, PyString>>,
        check: SerCheck,
    ) -> Result<(), S::Error> {
        // special case for None as it's very common e.g. as a default value
        if value.is_none() {
            Ok(())
        } else if check.enabled() {
            // note: I think this should never actually happen since we use `to_python(..., mode='json')` during
            // JSON serialization to "try" union branches, but it's here for completeness/correctness
            // in particular, in future we could allow errors instead of warnings on fallback
            Err(S::Error::custom(UNEXPECTED_TYPE_SER_MARKER))
        } else {
            self.fallback_warning(field_name, field_type, value);
            Ok(())
        }
    }

    fn fallback_warning(
        &mut self,
        field_name: Option<&Bound<'_, PyString>>,
        field_type: &str,
        value: &Bound<'_, PyAny>,
    ) {
        if self.mode != WarningsMode::None {
            self.register_warning(PydanticSerializationUnexpectedValue::new_from_parts(
                field_name.map(|name| name.clone().unbind()),
                Some(field_type.to_string()),
                Some(value.clone().unbind()),
            ));
        }
    }

    pub fn final_check(&self, py: Python) -> PyResult<()> {
        self.final_check_from(py, None)
    }

    /// `final_check()` with the warning, if any, attributed to `site` when given instead of the current Python
    /// frame.
    pub fn final_check_from(&self, py: Python, site: Option<&WarningSite>) -> PyResult<()> {
        if self.mode == WarningsMode::None {
            return Ok(());
        }

        if self.warnings.is_empty() {
            return Ok(());
        }

        let formatted_warnings: Vec<String> = self.warnings.iter().map(|w| w.__repr__(py)).collect();

        let message = format!("Pydantic serializer warnings:\n  {}", formatted_warnings.join("\n  "));
        if self.mode == WarningsMode::Warn {
            let user_warning_type = PyUserWarning::type_object(py);
            match site {
                None => PyErr::warn(py, &user_warning_type, &CString::new(message)?, 0),
                Some(site) => site.warn(py, user_warning_type.as_any(), &message),
            }
        } else {
            Err(PydanticSerializationError::new_err(message))
        }
    }
}

/// Where a Python frame would attribute a warning it emits (`warnings.warn(..., stacklevel=1)` semantics): the
/// file name of its code, its current line, and its globals (giving the module name and the warnings registry).
pub struct WarningSite {
    pub filename: Py<PyAny>,
    pub lineno: std::ffi::c_int,
    pub globals: Py<pyo3::types::PyDict>,
}

impl WarningSite {
    /// `warnings.warn(message, category)` as emitted from that frame: what `PyErr_WarnEx()` does (its context setup
    /// from the frame -- registry created in the globals on first use, module name from `__name__` -- then the
    /// explicit warning).
    pub fn warn(&self, py: Python, category: &Bound<'_, PyAny>, message: &str) -> PyResult<()> {
        use pyo3::types::{PyDict, PyDictMethods};

        let globals = self.globals.bind(py);
        let registry = match globals.get_item(intern!(py, "__warningregistry__"))? {
            Some(registry) => registry,
            None => {
                let registry = PyDict::new(py);
                globals.set_item(intern!(py, "__warningregistry__"), &registry)?;
                registry.into_any()
            }
        };
        let module = match globals.get_item(intern!(py, "__name__"))? {
            Some(module) if module.is_none() || module.is_instance_of::<PyString>() => module,
            _ => PyString::new(py, "<string>").into_any(),
        };
        let message = PyString::new(py, message);
        // SAFETY: valid object pointers; -1 is returned with an exception set.
        unsafe {
            if pyo3::ffi::PyErr_WarnExplicitObject(
                category.as_ptr(),
                message.as_ptr(),
                self.filename.as_ptr(),
                self.lineno,
                module.as_ptr(),
                registry.as_ptr(),
            ) == 0
            {
                Ok(())
            } else {
                Err(PyErr::fetch(py))
            }
        }
    }
}

impl ContainsRecursionState for SerializationState<'_> {
    fn access_recursion_state<R>(&mut self, f: impl FnOnce(&mut RecursionState) -> R) -> R {
        f(&mut self.rec_guard)
    }
}

pub(crate) struct ScopedSetState<'scope, 'py, P, T>
where
    P: for<'p> Fn(&'p mut SerializationState<'py>) -> &'p mut T,
{
    /// The state which has been set for the scope.
    state: &'scope mut SerializationState<'py>,
    /// A function that projects from the state to the field that has been set.
    projector: P,
    /// The previous value of the field that has been set.
    value: T,
}

impl<'py, P, T> Drop for ScopedSetState<'_, 'py, P, T>
where
    P: for<'drop> Fn(&'drop mut SerializationState<'py>) -> &'drop mut T,
{
    fn drop(&mut self) {
        std::mem::swap((self.projector)(self.state), &mut self.value);
    }
}

impl<'py, P, T> Deref for ScopedSetState<'_, 'py, P, T>
where
    P: for<'p> Fn(&'p mut SerializationState<'py>) -> &'p mut T,
{
    type Target = SerializationState<'py>;

    fn deref(&self) -> &Self::Target {
        self.state
    }
}

impl<'py, P, T> DerefMut for ScopedSetState<'_, 'py, P, T>
where
    P: for<'p> Fn(&'p mut SerializationState<'py>) -> &'p mut T,
{
    fn deref_mut(&mut self) -> &mut SerializationState<'py> {
        self.state
    }
}

type ScopedFieldNameState<'scope, 'py> = ScopedSetState<
    'scope,
    'py,
    for<'s> fn(&'s mut SerializationState<'py>) -> &'s mut Option<Bound<'py, PyString>>,
    Option<Bound<'py, PyString>>,
>;

type ScopedIncludeExcludeState<'scope, 'py> = ScopedSetState<
    'scope,
    'py,
    for<'s> fn(&'s mut SerializationState<'py>) -> &'s mut IncludeExclude<'py>,
    IncludeExclude<'py>,
>;

/// See `SerializationState::scoped_fields`.
pub(crate) struct FieldsScope<'scope, 'py> {
    state: &'scope mut SerializationState<'py>,
    field_name: Option<Bound<'py, PyString>>,
    include_exclude: IncludeExclude<'py>,
}

impl<'py> FieldsScope<'_, 'py> {
    /// Set the field name and include / exclude for the field about to be serialized (which stay until the next
    /// field's, or the end of the scope).
    #[inline]
    pub fn enter_field(&mut self, field_name: Bound<'py, PyString>, include_exclude: IncludeExclude<'py>) {
        self.state.field_name = Some(field_name);
        self.state.include_exclude = include_exclude;
    }

    /// The include / exclude applying to the run of fields as a whole (that of the state as the scope began).
    #[inline]
    pub fn fields_include_exclude(&self) -> &IncludeExclude<'py> {
        &self.include_exclude
    }
}

impl Drop for FieldsScope<'_, '_> {
    fn drop(&mut self) {
        std::mem::swap(&mut self.state.field_name, &mut self.field_name);
        std::mem::swap(&mut self.state.include_exclude, &mut self.include_exclude);
    }
}

impl<'py> Deref for FieldsScope<'_, 'py> {
    type Target = SerializationState<'py>;

    fn deref(&self) -> &Self::Target {
        self.state
    }
}

impl<'py> DerefMut for FieldsScope<'_, 'py> {
    fn deref_mut(&mut self) -> &mut SerializationState<'py> {
        self.state
    }
}
