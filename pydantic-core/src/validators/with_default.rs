use std::sync::Arc;

use pyo3::PyTraverseError;
use pyo3::PyVisit;
use pyo3::intern;
use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;
use pyo3::types::{PyBool, PyBytes, PyDict, PyFloat, PyFrozenSet, PyInt, PyList, PySet, PyString, PyTuple};

use super::{BuildValidator, CombinedValidator, DefinitionsBuilder, ValidationState, Validator, build_validator};
use crate::PydanticUndefinedType;
use crate::build_tools::composed_name;
use crate::build_tools::py_schema_err;
use crate::errors::{ErrorTypeDefaults, LocItem, ValError, ValResult};
use crate::input::Input;
use crate::py_gc::PyGcTraverse;
use crate::schema_keys::{BuildConfig, ConfigKey, SchemaKeys};
use crate::tools::SchemaDict;

static COPY_DEEPCOPY: PyOnceLock<Py<PyAny>> = PyOnceLock::new();

fn get_deepcopy(py: Python) -> PyResult<Py<PyAny>> {
    Ok(py.import("copy")?.getattr("deepcopy")?.unbind())
}

#[derive(Debug, Clone)]
pub enum DefaultType {
    None,
    Default(Py<PyAny>),
    DefaultFactory(Py<PyAny>, bool),
}

impl DefaultType {
    pub fn new(schema: &Bound<'_, PyDict>) -> PyResult<Self> {
        Self::from_schema(schema.py(), schema)
    }

    pub fn from_schema<'py>(py: Python<'py>, schema: &impl SchemaDict<'py>) -> PyResult<Self> {
        match (
            schema.get_as(intern!(py, "default"))?,
            schema.get_as(intern!(py, "default_factory"))?,
        ) {
            (Some(_), Some(_)) => py_schema_err!("'default' and 'default_factory' cannot be used together"),
            (Some(default), None) => Ok(Self::Default(default)),
            (None, Some(default_factory)) => Ok(Self::DefaultFactory(
                default_factory,
                schema
                    .get_as::<bool>(intern!(py, "default_factory_takes_data"))?
                    .unwrap_or(false),
            )),
            (None, None) => Ok(Self::None),
        }
    }

    pub fn default_value(&self, py: Python, validated_data: Option<&Bound<PyDict>>) -> PyResult<Option<Py<PyAny>>> {
        match self {
            Self::Default(default) => Ok(Some(default.clone_ref(py))),
            Self::DefaultFactory(default_factory, takes_data) => {
                let result = if *takes_data {
                    if let Some(data) = validated_data {
                        default_factory.call1(py, (data,))
                    } else {
                        default_factory.call1(py, ({},))
                    }
                } else {
                    default_factory.call0(py)
                };

                Ok(Some(result?))
            }
            Self::None => Ok(None),
        }
    }
}

impl PyGcTraverse for DefaultType {
    fn py_gc_traverse(&self, visit: &PyVisit<'_>) -> Result<(), PyTraverseError> {
        if let Self::Default(obj) | Self::DefaultFactory(obj, _) = self {
            visit.call(obj)?;
        }
        Ok(())
    }
}

#[derive(Debug, Clone)]
enum OnError {
    Raise,
    Omit,
    Default,
}

pub struct WithDefaultValidator {
    default: DefaultType,
    on_error: OnError,
    validator: Arc<CombinedValidator>,
    validate_default: bool,
    copy_default: bool,
    /// whether a `copy_default` default is plain data (see `is_plain_data()`; as of the build: a mutable default later
    /// modified in place into holding objects with copy hooks of their own would go unnoticed by `is_inert()`)
    plain_default: bool,
    name: String,
    undefined: Py<PyAny>,
}

// (what `#[derive(Debug)]` produced before the derived `plain_default` flag, which is left out: the representation
// is that of the schema)
#[allow(clippy::missing_fields_in_debug)]
impl std::fmt::Debug for WithDefaultValidator {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        crate::tools::debug_struct(
            f,
            "WithDefaultValidator",
            &[
                ("default", &self.default),
                ("on_error", &self.on_error),
                ("validator", &self.validator),
                ("validate_default", &self.validate_default),
                ("copy_default", &self.copy_default),
                ("name", &self.name),
                ("undefined", &self.undefined),
            ],
        )
    }
}

impl BuildValidator for WithDefaultValidator {
    const EXPECTED_TYPE: &'static str = "default";

    fn build(
        schema: &Bound<'_, PyDict>,
        config: Option<&Bound<'_, PyDict>>,
        definitions: &mut DefinitionsBuilder<Arc<CombinedValidator>>,
    ) -> PyResult<Arc<CombinedValidator>> {
        let py = schema.py();
        let schema = &SchemaKeys::new_typed(schema, definitions)?;
        let config = BuildConfig::new(config, definitions);
        // (looked up first — used below — so that for the usual `{'type', 'schema', 'default'}` node all the
        // optional keys are known to be absent by the time they are asked for)
        let sub_schema = schema.get_item(intern!(py, "schema"))?;
        let default = DefaultType::from_schema(py, schema)?;
        let on_error = match schema
            .get_as::<Bound<'_, PyString>>(intern!(py, "on_error"))?
            .as_ref()
            .map(|s| s.to_str())
            .transpose()?
        {
            Some("raise") | None => OnError::Raise,
            Some("omit") => OnError::Omit,
            Some("default") => {
                if matches!(default, DefaultType::None) {
                    return py_schema_err!("'on_error = default' requires a `default` or `default_factory`");
                }
                OnError::Default
            }
            // schema validation means other values are impossible
            _ => unreachable!(),
        };

        let sub_schema = SchemaKeys::required(sub_schema, intern!(py, "schema"))?;
        let validator = build_validator(&sub_schema, config.dict(), definitions)?;

        let (copy_default, plain_default) = if let DefaultType::Default(default_obj) = &default {
            let default_obj = default_obj.bind(py);
            let copy_default = default_obj.hash().is_err();
            (copy_default, copy_default && is_plain_data(default_obj, 0))
        } else {
            (false, false)
        };

        let name = composed_name(Self::EXPECTED_TYPE, &[validator.get_name()], "");

        Ok(CombinedValidator::WithDefault(Self {
            default,
            on_error,
            validator,
            validate_default: schema
                .get_as_or_config(intern!(py, "validate_default"), config, ConfigKey::ValidateDefault)?
                .unwrap_or(false),
            copy_default,
            plain_default,
            name,
            undefined: PydanticUndefinedType::get(py).clone_ref(schema.py()).into_any(),
        })
        .into())
    }
}

/// Whether `obj` is plain data: recursively (up to a small depth), exact `dict` / `list` / `tuple` / `set` /
/// `frozenset` containers of exact `str` / `int` / `float` / `bool` / `bytes` / `None` -- something whose deep copy
/// (`copy.deepcopy()`) runs nothing but the `copy` module and these types' own machinery.
fn is_plain_data(obj: &Bound<'_, PyAny>, depth: u8) -> bool {
    if obj.is_exact_instance_of::<PyString>()
        || obj.is_exact_instance_of::<PyInt>()
        || obj.is_exact_instance_of::<PyFloat>()
        || obj.is_exact_instance_of::<PyBool>()
        || obj.is_exact_instance_of::<PyBytes>()
        || PyAnyMethods::is_none(obj)
    {
        return true;
    }
    if depth >= 8 {
        return false;
    }
    if let Ok(dict) = obj.cast_exact::<PyDict>() {
        dict.iter()
            .all(|(k, v)| is_plain_data(&k, depth + 1) && is_plain_data(&v, depth + 1))
    } else if let Ok(list) = obj.cast_exact::<PyList>() {
        list.iter().all(|item| is_plain_data(&item, depth + 1))
    } else if let Ok(tuple) = obj.cast_exact::<PyTuple>() {
        tuple.iter().all(|item| is_plain_data(&item, depth + 1))
    } else if let Ok(set) = obj.cast_exact::<PySet>() {
        set.iter().all(|item| is_plain_data(&item, depth + 1))
    } else if let Ok(set) = obj.cast_exact::<PyFrozenSet>() {
        set.iter().all(|item| is_plain_data(&item, depth + 1))
    } else {
        false
    }
}

impl_py_gc_traverse!(WithDefaultValidator { default, validator });

impl Validator for WithDefaultValidator {
    fn validate<'py>(
        &self,
        py: Python<'py>,
        input: &(impl Input<'py> + ?Sized),
        state: &mut ValidationState<'_, 'py>,
    ) -> ValResult<Py<PyAny>> {
        if input.as_python().is_some_and(|py_input| py_input.is(&self.undefined)) {
            Ok(self.default_value(py, None::<usize>, state)?.unwrap())
        } else {
            match self.validator.validate(py, input, state) {
                Ok(v) => Ok(v),
                Err(e) => match e {
                    ValError::UseDefault => Ok(self.default_value(py, None::<usize>, state)?.ok_or(e)?),
                    e => match self.on_error {
                        OnError::Raise => Err(e),
                        OnError::Default => Ok(self.default_value(py, None::<usize>, state)?.ok_or(e)?),
                        OnError::Omit => Err(ValError::Omit),
                    },
                },
            }
        }
    }

    fn default_value<'py>(
        &self,
        py: Python<'py>,
        outer_loc: Option<impl Into<LocItem>>,
        state: &mut ValidationState<'_, 'py>,
    ) -> ValResult<Option<Py<PyAny>>> {
        if matches!(self.default, DefaultType::DefaultFactory(_, true)) && state.has_field_error {
            // The default factory might use data from fields that failed to validate, and this results
            // in an unhelpul error.
            let mut err = ValError::new(
                ErrorTypeDefaults::DefaultFactoryNotCalled,
                PydanticUndefinedType::get(py).bind(py).clone().into_any(),
            );
            if let Some(outer_loc) = outer_loc {
                err = err.with_outer_location(outer_loc);
            }
            return Err(err);
        }
        match self.default.default_value(py, state.data.as_ref())? {
            Some(stored_dft) => {
                let dft: Py<PyAny> = if self.copy_default {
                    let deepcopy_func = COPY_DEEPCOPY.get_or_init(py, || get_deepcopy(py).unwrap());
                    deepcopy_func.call1(py, (&stored_dft,))?
                } else {
                    stored_dft
                };
                if self.validate_default {
                    match self.validate(py, dft.bind(py), state) {
                        Ok(v) => Ok(Some(v)),
                        Err(e) => {
                            if let Some(outer_loc) = outer_loc {
                                Err(e.with_outer_location(outer_loc))
                            } else {
                                Err(e)
                            }
                        }
                    }
                } else {
                    Ok(Some(dft))
                }
            }
            None => Ok(None),
        }
    }

    fn is_inert(&self, visit: &mut super::InertVisit) -> bool {
        // a default factory gets called, and a default to copy deep-copied (`__deepcopy__()` & co., unless plain data)
        matches!(self.default, DefaultType::None | DefaultType::Default(_))
            && (!self.copy_default || self.plain_default)
            && self.validator.is_inert(visit)
    }

    fn may_quick_reject(&self) -> bool {
        self.validator.may_quick_reject()
    }

    fn quick_reject<'py>(&self, input: &(impl Input<'py> + ?Sized), state: &mut ValidationState<'_, 'py>) -> bool {
        // (as in `validate()`: only a plain failure of the inner validation of an actual input is a failure)
        matches!(self.on_error, OnError::Raise)
            && !input.as_python().is_some_and(|py_input| py_input.is(&self.undefined))
            && self.validator.quick_reject(input, state)
    }

    fn adds_fields_set(&self) -> bool {
        self.validator.adds_fields_set()
    }

    fn get_name(&self) -> &str {
        &self.name
    }
}

impl WithDefaultValidator {
    /// The default value itself when getting the default comes down to just that: a plain `default` (no factory)
    /// that is neither copied (hashable, i.e. immutable as far as this goes) nor validated -- what
    /// `default_value()` returns a new reference to then, minus the dispatch (see the model fields / typed dict
    /// field loops, most optional fields being absent `= None` ones).
    #[inline]
    pub(super) fn plain_default(&self) -> Option<&Py<PyAny>> {
        match &self.default {
            DefaultType::Default(default) if !self.copy_default && !self.validate_default => Some(default),
            _ => None,
        }
    }

    /// The validator of actual inputs (and of the default, if `validate_default`).
    pub fn validator(&self) -> &CombinedValidator {
        &self.validator
    }

    /// Whether a failure of the inner validation of an actual input is a failure (`on_error='raise'`, the default).
    pub fn raises_inner_errors(&self) -> bool {
        matches!(self.on_error, OnError::Raise)
    }

    pub fn has_default(&self) -> bool {
        !matches!(self.default, DefaultType::None)
    }

    pub fn omit_on_error(&self) -> bool {
        matches!(self.on_error, OnError::Omit)
    }
}
