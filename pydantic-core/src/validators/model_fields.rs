use std::sync::{Arc, OnceLock};

use jiter::JsonObject;
use jiter::JsonValue;
use pyo3::IntoPyObjectExt;
use pyo3::exceptions::PyKeyError;
use pyo3::intern;
use pyo3::prelude::*;
use pyo3::pybacked::PyBackedStr;
use pyo3::types::{PyDict, PySet, PyString, PyType};
use smallvec::SmallVec;

use crate::build_tools::ExtraBehavior;
use crate::build_tools::py_schema_err;
use crate::errors::LocItem;
use crate::errors::{ErrorType, ErrorTypeDefaults, ValError, ValLineError, ValResult};
use crate::input::ConsumeIterator;
use crate::input::EitherString;
use crate::input::{BorrowInput, Input, ValidatedDict, ValidationMatch};
use crate::lookup_key::LookupPathCollection;
use crate::lookup_key::LookupType;
use crate::schema_keys::{BuildConfig, ConfigKey, SchemaKeys};
use crate::tools::SchemaDict;
use crate::tools::new_py_string;
use crate::validators::literal::LiteralLookup;
#[cfg(not(any(PyPy, GraalPy, Py_LIMITED_API, Py_GIL_DISABLED)))]
use crate::validators::shared::dict_scan::{self, DictScan, ScanResult};
use crate::validators::shared::fields_set::{FieldsSetBuilder, FieldsSetTemplates};
use crate::validators::shared::lookup_tree::LookupFieldInfo;
use crate::validators::shared::lookup_tree::LookupTree;
use crate::validators::shared::model_dict::{DictTemplate, ModelDict};
use crate::validators::shared::used_keys::UsedKeys;

use super::{BuildValidator, CombinedValidator, DefinitionsBuilder, ValidationState, Validator, build_validator};

#[derive(Debug)]
struct Field {
    name: PyBackedStr,
    lookup_path_collection: LookupPathCollection,
    validator: Arc<CombinedValidator>,
    frozen: bool,
}

impl_py_gc_traverse!(Field { validator });

/// A field by which `quick_reject()` may tell that a validation fails from the input dict / JSON object alone: one
/// looked up by plain keys (no alias *path*) which is required (no default whatsoever: it fails if the field is
/// missing), or gets validated -- possibly under a default -- as a literal of strings (it fails for most values but
/// the expected ones, see `LiteralLookup::certainly_no_match_py()`), or both.
#[derive(Debug)]
struct Discriminant {
    field_index: usize,
    required: bool,
    by_value: bool,
}

impl Discriminant {
    fn for_field(field_index: usize, field: &Field) -> Option<Self> {
        // (the path by name is always a plain key)
        if !field
            .lookup_path_collection
            .by_alias
            .iter()
            .all(|path| path.rest().is_empty())
        {
            return None;
        }
        let required = field.validator.never_has_default();
        let by_value = worth_quick_reject_by_value(&field.validator);
        (required || by_value).then_some(Self {
            field_index,
            required,
            by_value,
        })
    }
}

/// Whether the `quick_reject()` of a field validator is worth a lookup of the field value: a literal of strings, as
/// is or under a default.
fn worth_quick_reject_by_value(validator: &CombinedValidator) -> bool {
    match validator {
        CombinedValidator::Literal(literal) => literal.expects_only_strings(),
        CombinedValidator::WithDefault(with_default) => worth_quick_reject_by_value(with_default.validator()),
        _ => false,
    }
}

pub struct ModelFieldsValidator {
    fields: Vec<Field>,
    model_name: Box<str>,
    extra_behavior: ExtraBehavior,
    extras_validator: Option<Arc<CombinedValidator>>,
    extras_keys_validator: Option<Arc<CombinedValidator>>,
    strict: bool,
    from_attributes: bool,
    loc_by_alias: bool,
    lookup: LookupTree,
    validate_by_alias: Option<bool>,
    validate_by_name: Option<bool>,
    /// see `quick_reject()`; derived from `fields` when first needed (by a union: nothing at build / import time)
    discriminants: OnceLock<Box<[Discriminant]>>,
    /// `is_inert()`, once known unconditionally
    inert: OnceLock<bool>,
    /// see `FieldsDerived`; derived from `fields` when a validation first needs it (nothing at build / import time,
    /// and one pointer in the validator: `CombinedValidator` keeps its size)
    derived: OnceLock<Box<FieldsDerived>>,
}

/// What validations derive from the fields once, the first time one needs it, and the per-validator state they keep.
struct FieldsDerived {
    /// see `ModelFieldsValidator::new_model_dict()`
    dict_template: Option<DictTemplate>,
    /// see `fields_set`: the `__pydantic_fields_set__` sets built lately, by fields present
    fields_set_templates: FieldsSetTemplates,
    /// see `ModelFieldsValidator::validate_by_get_item()`
    #[cfg(not(any(PyPy, GraalPy, Py_LIMITED_API, Py_GIL_DISABLED)))]
    dict_scan: Option<DictScan>,
}

// (what `#[derive(Debug)]` produced before the derived `discriminants` / `inert` state, which is left out: the
// representation is that of the schema)
#[allow(clippy::missing_fields_in_debug)]
impl std::fmt::Debug for ModelFieldsValidator {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        crate::tools::debug_struct(
            f,
            "ModelFieldsValidator",
            &[
                ("fields", &self.fields),
                ("model_name", &self.model_name),
                ("extra_behavior", &self.extra_behavior),
                ("extras_validator", &self.extras_validator),
                ("extras_keys_validator", &self.extras_keys_validator),
                ("strict", &self.strict),
                ("from_attributes", &self.from_attributes),
                ("loc_by_alias", &self.loc_by_alias),
                ("lookup", &self.lookup),
                ("validate_by_alias", &self.validate_by_alias),
                ("validate_by_name", &self.validate_by_name),
            ],
        )
    }
}

impl BuildValidator for ModelFieldsValidator {
    const EXPECTED_TYPE: &'static str = "model-fields";

    fn build(
        schema: &Bound<'_, PyDict>,
        config: Option<&Bound<'_, PyDict>>,
        definitions: &mut DefinitionsBuilder<Arc<CombinedValidator>>,
    ) -> PyResult<Arc<CombinedValidator>> {
        let py = schema.py();

        let schema = &SchemaKeys::new_typed(schema, definitions)?;
        let config_dict = config;
        let config = BuildConfig::new(config, definitions);
        // The items used further down are looked up first (`computed_fields` isn't used at all by the validator),
        // so that for the usual `{'type', 'fields', 'model_name', 'computed_fields'}` node all the optional keys
        // are known to be absent by the time they are asked for:
        let fields_dict = schema.get_item(intern!(py, "fields"))?;
        let model_name = schema.get_item(intern!(py, "model_name"))?;
        schema.contains(intern!(py, "computed_fields"))?;

        let strict = schema.is_strict(config)?;

        let from_attributes = schema
            .get_as_or_config(intern!(py, "from_attributes"), config, ConfigKey::FromAttributes)?
            .unwrap_or(false);

        let extra_behavior = ExtraBehavior::from_keys_or_config(schema, config, ExtraBehavior::Ignore)?;

        let extras_validator = match (schema.get_item(intern!(py, "extras_schema"))?, &extra_behavior) {
            (Some(v), ExtraBehavior::Allow) => Some(build_validator(&v, config_dict, definitions)?),
            (Some(_), _) => return py_schema_err!("extras_schema can only be used if extra_behavior=allow"),
            (_, _) => None,
        };
        let extras_keys_validator = match (schema.get_item(intern!(py, "extras_keys_schema"))?, &extra_behavior) {
            (Some(v), ExtraBehavior::Allow) => Some(build_validator(&v, config_dict, definitions)?),
            (Some(_), _) => return py_schema_err!("extras_keys_schema can only be used if extra_behavior=allow"),
            (_, _) => None,
        };
        let model_name: Box<str> = match model_name {
            Some(name) => name.extract::<String>()?.into(),
            None => "Model".into(),
        };

        let fields_dict = SchemaKeys::required(fields_dict, intern!(py, "fields"))?;
        let fields_dict = fields_dict.cast::<PyDict>()?;
        let mut fields: Vec<Field> = Vec::with_capacity(fields_dict.len());

        for (key, value) in fields_dict {
            let field_info = value.cast::<PyDict>()?;
            let name: PyBackedStr = key.extract()?;

            let schema = field_info.get_as_req(intern!(py, "schema"))?;

            let validator = match build_validator(&schema, config_dict, definitions) {
                Ok(v) => v,
                Err(err) => return py_schema_err!("Field \"{name}\":\n  {err}"),
            };

            let validation_alias = field_info.get_as(intern!(py, "validation_alias"))?;
            let lookup_path_collection = LookupPathCollection::new(validation_alias, name.clone())?;

            fields.push(Field {
                name,
                lookup_path_collection,
                validator,
                frozen: field_info.get_as::<bool>(intern!(py, "frozen"))?.unwrap_or(false),
            });
        }

        let lookup = LookupTree::from_fields(&fields, |field| &field.lookup_path_collection);

        Ok(CombinedValidator::ModelFields(Self {
            fields,
            model_name,
            extra_behavior,
            extras_validator,
            extras_keys_validator,
            strict,
            from_attributes,
            loc_by_alias: config.get_as(ConfigKey::LocByAlias)?.unwrap_or(true),
            lookup,
            validate_by_alias: config.get_as(ConfigKey::ValidateByAlias)?,
            validate_by_name: config.get_as(ConfigKey::ValidateByName)?,
            discriminants: OnceLock::new(),
            inert: OnceLock::new(),
            derived: OnceLock::new(),
        })
        .into())
    }
}

impl_py_gc_traverse!(ModelFieldsValidator {
    fields,
    extras_validator
});

impl Validator for ModelFieldsValidator {
    fn validate<'py>(
        &self,
        py: Python<'py>,
        input: &(impl Input<'py> + ?Sized),
        state: &mut ValidationState<'_, 'py>,
    ) -> ValResult<Py<PyAny>> {
        let (model_dict, model_extra_dict_op, fields_set) = self.validate_fields(py, input, state)?;
        Ok((model_dict, model_extra_dict_op, fields_set).into_py_any(py)?)
    }

    fn validate_assignment<'py>(
        &self,
        py: Python<'py>,
        obj: &Bound<'py, PyAny>,
        field_name: &PyBackedStr,
        field_value: &Bound<'py, PyAny>,
        state: &mut ValidationState<'_, 'py>,
    ) -> ValResult<Py<PyAny>> {
        let dict = obj.cast::<PyDict>()?;
        let extra_behavior = state.extra_behavior_or(self.extra_behavior);

        let get_updated_dict = |output: &Bound<'py, PyAny>| {
            dict.set_item(field_name, output)?;
            Ok(dict)
        };

        let prepare_result = |result: ValResult<Py<PyAny>>| match result {
            Ok(output) => get_updated_dict(&output.into_bound(py)),
            Err(ValError::LineErrors(line_errors)) => {
                let errors = line_errors
                    .into_iter()
                    .map(|e| e.with_outer_location(field_name.clone()))
                    .collect();
                Err(ValError::LineErrors(errors))
            }
            Err(err) => Err(err),
        };

        // by using dict but removing the field in question, we match V1 behaviour
        let data_dict = dict.copy()?;
        if let Err(err) = data_dict.del_item(field_name) {
            // KeyError is fine here as the field might not be in the dict
            if !err.get_type(py).is(PyType::new::<PyKeyError>(py)) {
                return Err(err.into());
            }
        }

        let new_data = {
            let state = &mut state.scoped_set_data(Some(data_dict));

            if let Some(field) = self.fields.iter().find(|f| &*f.name == field_name) {
                if field.frozen {
                    return Err(ValError::new_with_loc(
                        ErrorTypeDefaults::FrozenField,
                        field_value,
                        &*field.name,
                    ));
                }

                let state = &mut state.scoped_set_field_name(Some(field.name.as_py_str().bind(py).clone()));

                prepare_result(field.validator.validate(py, field_value, state))?
            } else {
                // Handle extra (unknown) field
                // We partially use the extra_behavior for initialization / validation
                // to determine how to handle assignment
                // For models / typed dicts we forbid assigning extra attributes
                // unless the user explicitly set extra_behavior to 'allow'
                match extra_behavior {
                    ExtraBehavior::Allow => match self.extras_validator {
                        Some(ref validator) => prepare_result(validator.validate(py, field_value, state))?,
                        None => get_updated_dict(field_value)?,
                    },
                    ExtraBehavior::Forbid | ExtraBehavior::Ignore => {
                        return Err(ValError::new_with_loc(
                            ErrorType::NoSuchAttribute {
                                attribute: field_name.to_string(),
                                context: None,
                            },
                            field_value,
                            field_name.to_string(),
                        ));
                    }
                }
            }
        };

        let new_extra = match &extra_behavior {
            ExtraBehavior::Allow => {
                let non_extra_data = PyDict::new(py);
                self.fields.iter().try_for_each(|f| -> PyResult<()> {
                    let Some(popped_value) = new_data.get_item(&f.name)? else {
                        // field not present in __dict__ for some reason; let the rest of the
                        // validation pipeline handle it later
                        return Ok(());
                    };
                    new_data.del_item(&f.name)?;
                    non_extra_data.set_item(&f.name, popped_value)?;
                    Ok(())
                })?;
                let new_extra = new_data.copy()?;
                new_data.clear();
                new_data.update(non_extra_data.as_mapping())?;
                new_extra.into()
            }
            _ => py.None(),
        };

        let fields_set = PySet::new(py, &[field_name.to_string()])?;
        Ok((new_data, new_extra, fields_set).into_py_any(py)?)
    }

    fn is_inert(&self, visit: &mut super::InertVisit) -> bool {
        if let Some(inert) = self.inert.get() {
            return *inert;
        }
        let inert = self.fields.iter().all(|f| f.validator.is_inert(visit))
            && self.extras_validator.as_ref().is_none_or(|v| v.is_inert(visit))
            && self.extras_keys_validator.as_ref().is_none_or(|v| v.is_inert(visit));
        if visit.is_definitive() {
            let _ = self.inert.set(inert);
        }
        inert
    }

    /// Whether the validation of this exact `dict` / JSON object is known to fail on a `Discriminant` field -- looked
    /// up as `validate_by_get_item()` / `validate_json_by_iteration()` do -- and to be inert.
    fn may_quick_reject(&self) -> bool {
        !self.discriminants().is_empty()
    }

    fn quick_reject<'py>(&self, input: &(impl Input<'py> + ?Sized), state: &mut ValidationState<'_, 'py>) -> bool {
        if self.discriminants().is_empty() || !self.inert.get().copied().unwrap_or_else(|| self.inert_definitive()) {
            return false;
        }
        let fields = if let Some(py_input) = input.as_python() {
            match py_input.cast_exact::<PyDict>() {
                Ok(dict) => QuickRejectInput::Dict(dict),
                Err(_) => return false,
            }
        } else if let Some(JsonValue::Object(json_object)) = input.as_json() {
            QuickRejectInput::Json(json_object)
        } else {
            return false;
        };
        let Ok(lookup_type) = LookupType::from_bools(
            state.validate_by_alias_or(self.validate_by_alias),
            state.validate_by_name_or(self.validate_by_name),
        ) else {
            return false;
        };
        let reject = self.discriminants().iter().any(|discriminant| {
            let field = &self.fields[discriminant.field_index];
            let mut paths = field.lookup_path_collection.lookup_paths(lookup_type);
            match fields {
                QuickRejectInput::Dict(dict) => {
                    match paths.find_map(|path| path.py_dict_plain_item(dict).transpose()) {
                        Some(Ok(value)) => discriminant.by_value && field.validator.quick_reject(value.as_any(), state),
                        // (something went wrong: can't tell / for the actual validation to deal with)
                        Some(Err(_)) => false,
                        None => discriminant.required,
                    }
                }
                QuickRejectInput::Json(json_object) => {
                    match paths.find_map(|path| path.json_get(json_object).transpose()) {
                        Some(Ok(value)) => discriminant.by_value && field.validator.quick_reject(value, state),
                        Some(Err(_)) => false,
                        None => discriminant.required,
                    }
                }
            }
        });
        if reject {
            // (what `validate()` does to the state on the way to that failure)
            state.allow_partial = false.into();
        }
        reject
    }

    fn get_name(&self) -> &str {
        Self::EXPECTED_TYPE
    }
}

/// see `ModelFieldsValidator::quick_reject()`
enum QuickRejectInput<'a, 'py, 'j> {
    Dict(&'a Bound<'py, PyDict>),
    Json(&'a JsonObject<'j>),
}

/// What a union's `TagIndex` shares between members about the `quick_reject()` of this validator, see `tag_probe()`.
pub struct FieldsTagProbe<'a> {
    /// the one plain key the field is looked up by, whatever the lookup type
    pub key: &'a Py<PyString>,
    /// no default: an input without the key is rejected
    pub required: bool,
    /// the strings expected of the value (any other exact `str` is rejected, see `LiteralLookup::certainly_no_match_py()`)
    pub literal: &'a LiteralLookup<Py<PyAny>>,
}

impl ModelFieldsValidator {
    /// The `Discriminant` fields (see there), established once.
    #[inline]
    fn discriminants(&self) -> &[Discriminant] {
        self.discriminants.get_or_init(|| {
            self.fields
                .iter()
                .enumerate()
                .filter_map(|(index, field)| Discriminant::for_field(index, field))
                .collect()
        })
    }

    /// `is_inert()`, established unconditionally (hence cached).
    #[cold]
    fn inert_definitive(&self) -> bool {
        self.is_inert(&mut super::InertVisit::default())
    }

    /// A new dict for the fields values (`__dict__` to be): *templated* if that pays and is safe (see `model_dict`:
    /// every field name is in there from the start, and the fields values must be `set()` in schema order), a plain
    /// new dict to build key by key otherwise.
    ///
    /// While the fields get validated a templated dict differs from the key-by-key one (`None` under the names not
    /// reached yet), and it is what `info.data` / a default factory taking the data would show: templating is only
    /// used when this validation `is_inert()` -- runs no code that could look. Should a field end up left out of the
    /// dict (`on_error='omit'`), `without_omitted()` rebuilds it key by key.
    ///
    /// A field with a plain default (`WithDefaultValidator::plain_default()`) has that as its value in the template if
    /// possible (see `model_dict`): missing, it then needs nothing done (`ModelDict::default_in_place()`).
    #[inline]
    fn new_model_dict<'py>(&self, py: Python<'py>) -> PyResult<ModelDict<'_, 'py>> {
        ModelDict::new(py, self.derived(py).dict_template.as_ref())
    }

    /// See `FieldsDerived` (established once).
    #[inline]
    fn derived(&self, py: Python<'_>) -> &FieldsDerived {
        self.derived.get_or_init(|| Box::new(self.derive(py)))
    }

    #[cold]
    fn derive(&self, py: Python<'_>) -> FieldsDerived {
        // (only for inert fields: user code would see the placeholders of a templated dict in `info.data`)
        let dict_template = self.inert_cached().then(|| {
            let fields: Vec<(&Bound<'_, PyString>, Option<&Bound<'_, PyAny>>)> = (self.fields.iter())
                .map(|f| {
                    let default = match f.validator.as_ref() {
                        CombinedValidator::WithDefault(with_default) => with_default.plain_default(),
                        _ => None,
                    };
                    (f.name.as_py_str().bind(py), default.map(|default| default.bind(py)))
                })
                .collect();
            DictTemplate::new(py, &fields)
        });
        #[cfg(not(any(PyPy, GraalPy, Py_LIMITED_API, Py_GIL_DISABLED)))]
        let dict_scan = {
            let optional = (self.fields.iter()).filter(|field| !field.validator.never_has_default());
            (optional.count() >= dict_scan::MIN_OPTIONAL_FIELDS)
                .then(|| DictScan::new(py, self.fields.iter().map(|field| &field.lookup_path_collection)))
                .flatten()
        };
        FieldsDerived {
            dict_template: dict_template.flatten(),
            fields_set_templates: FieldsSetTemplates::new(),
            #[cfg(not(any(PyPy, GraalPy, Py_LIMITED_API, Py_GIL_DISABLED)))]
            dict_scan,
        }
    }

    /// See `new_model_dict()`: the key-by-key equivalent of a templated `model_dict` whose fields at the `omitted`
    /// indexes are to be left out.
    #[cold]
    fn without_omitted<'py>(
        &self,
        py: Python<'py>,
        model_dict: &Bound<'py, PyDict>,
        omitted: &[usize],
    ) -> PyResult<Bound<'py, PyDict>> {
        let dict = PyDict::new(py);
        for (index, field) in self.fields.iter().enumerate() {
            if omitted.contains(&index) {
                continue;
            }
            let name = field.name.as_py_str().bind(py);
            if let Some(value) = model_dict.get_item(name)? {
                dict.set_item(name, value)?;
            }
        }
        Ok(dict)
    }

    /// `is_inert()` from the cache, established unconditionally the first time.
    #[inline]
    fn inert_cached(&self) -> bool {
        self.inert.get().copied().unwrap_or_else(|| self.inert_definitive())
    }

    /// The `DictScan` of the fields (see there), if they qualify, established once.
    #[cfg(not(any(PyPy, GraalPy, Py_LIMITED_API, Py_GIL_DISABLED)))]
    #[inline]
    fn dict_scan(&self, py: Python<'_>) -> Option<&DictScan> {
        self.derived(py).dict_scan.as_ref()
    }

    /// For a union's `TagIndex`: if this validator is inert, its first `Discriminant` field validated as a literal
    /// of strings (as is, or under a default reporting its failures) and looked up by one and the same plain key
    /// under any lookup type -- i.e. what `quick_reject()` would look at first, whatever the state, and reject by.
    pub fn tag_probe(&self) -> Option<FieldsTagProbe<'_>> {
        if !self.inert.get().copied().unwrap_or_else(|| self.inert_definitive()) {
            return None;
        }
        self.discriminants().iter().find_map(|discriminant| {
            let field = &self.fields[discriminant.field_index];
            let paths = &field.lookup_path_collection;
            let key = paths.by_name.first_key();
            if !(paths.by_alias.iter()).all(|path| path.rest().is_empty() && path.first_key() == key) {
                return None;
            }
            let literal = match &*field.validator {
                CombinedValidator::Literal(literal) => literal,
                CombinedValidator::WithDefault(with_default) if with_default.raises_inner_errors() => {
                    match with_default.validator() {
                        CombinedValidator::Literal(literal) => literal,
                        _ => return None,
                    }
                }
                _ => return None,
            };
            literal.expects_only_strings().then(|| FieldsTagProbe {
                key: paths.by_name.first_item().0.as_py_str(),
                required: discriminant.required,
                literal: literal.lookup(),
            })
        })
    }

    /// For a union about to skip this (inert) validation of an exact dict / JSON object, its outcome being known or
    /// moot (`TagIndex`, dominated members): what else `validate()` could come to depending on the state -- raise an
    /// exception, for an invalid lookup type: no skipping then -- and, if skipping, what it does to the state.
    pub fn skip(&self, state: &mut ValidationState<'_, '_>) -> bool {
        let skip =
            state.validate_by_alias_or(self.validate_by_alias) || state.validate_by_name_or(self.validate_by_name);
        if skip {
            state.allow_partial = false.into();
        }
        skip
    }

    /// For a union's dominated members: the most a validation by this validator may add to `state.fields_set_count`
    /// each time it counts the fields set (see `fields_set_countings()`), if simple to bound: no `extra='allow'`
    /// (subject to `max_fields_set_holds()` at validation time) and no field validation adding anything itself (nested
    /// models...), in which case that's the number of fields.
    pub fn max_fields_set(&self) -> Option<usize> {
        (self.extra_behavior != ExtraBehavior::Allow && self.fields.iter().all(|f| !f.validator.adds_fields_set()))
            .then_some(self.fields.len())
    }

    /// How many times a validation of `input` counts the fields set into `state.fields_set_count`: once for a JSON
    /// input (`validate_fields()`), twice for any other (`validate_by_get_item()`, then `validate_fields()` again).
    pub fn fields_set_countings<'py>(input: &(impl Input<'py> + ?Sized)) -> usize {
        if input.as_json().is_some() { 1 } else { 2 }
    }

    /// Whether `max_fields_set()` holds in this validation state (no `extra='allow'` override).
    pub fn max_fields_set_holds(&self, state: &ValidationState<'_, '_>) -> bool {
        state.extra_behavior_or(self.extra_behavior) != ExtraBehavior::Allow
    }
}

pub(super) type ValidatedModelFields<'py> = (Bound<'py, PyDict>, Option<Bound<'py, PyDict>>, Bound<'py, PySet>);

impl ModelFieldsValidator {
    /// The validation itself, returning the `(model_dict, model_extra, fields_set)` triple directly (`validate()`
    /// wraps it in a Python tuple, `ModelValidator` uses it as is).
    pub(super) fn validate_fields<'py>(
        &self,
        py: Python<'py>,
        input: &(impl Input<'py> + ?Sized),
        state: &mut ValidationState<'_, 'py>,
    ) -> ValResult<ValidatedModelFields<'py>> {
        // this validator does not yet support partial validation, disable it to avoid incorrect results
        state.allow_partial = false.into();

        let strict = state.strict_or(self.strict);
        let extra_behavior = state.extra_behavior_or(self.extra_behavior);
        let from_attributes = state.extra().from_attributes.unwrap_or(self.from_attributes);

        let (model_dict, mut model_extra_dict_op, fields_set) = if let Some(json_input) = input.as_json() {
            let JsonValue::Object(json_object) = json_input else {
                return Err(ValError::new(
                    ErrorType::ModelType {
                        context: None,
                        class_name: self.model_name.to_string(),
                    },
                    input,
                ));
            };
            self.validate_json_by_iteration(py, json_input, json_object, state)?
        } else {
            // we convert the DictType error to a ModelType error
            let dict = match input.validate_model_fields(strict, from_attributes) {
                Ok(d) => d,
                Err(ValError::LineErrors(errors)) => {
                    let errors: Vec<ValLineError> = errors
                        .into_iter()
                        .map(|e| match e.error_type {
                            ErrorType::DictType { .. } => {
                                let mut e = e;
                                e.error_type = ErrorType::ModelType {
                                    class_name: self.model_name.to_string(),
                                    context: None,
                                };
                                e
                            }
                            _ => e,
                        })
                        .collect();
                    return Err(ValError::LineErrors(errors));
                }
                Err(err) => return Err(err),
            };
            self.validate_by_get_item(py, input, dict, state)?
        };
        state.add_fields_set(fields_set.len());

        // if we have extra=allow, but we didn't create a dict because we were validating
        // from attributes, set it now so __pydantic_extra__ is always a dict if extra=allow
        if matches!(extra_behavior, ExtraBehavior::Allow) && model_extra_dict_op.is_none() {
            model_extra_dict_op = Some(PyDict::new(py));
        }

        Ok((model_dict, model_extra_dict_op, fields_set))
    }

    // (one caller per input type: `validate_fields()`, which it is best folded into)
    #[inline]
    fn validate_by_get_item<'py>(
        &self,
        py: Python<'py>,
        input: &(impl Input<'py> + ?Sized),
        dict: impl ValidatedDict<'py>,
        state: &mut ValidationState<'_, 'py>,
    ) -> ValResult<ValidatedModelFields<'py>> {
        let extra_behavior = state.extra_behavior_or(self.extra_behavior);
        let mut model_dict = self.new_model_dict(py)?;
        let templated = model_dict.is_templated();
        // the indexes of the fields left out of a templated `model_dict` (see `new_model_dict()`)
        let mut omitted: Vec<usize> = Vec::new();
        let mut model_extra_dict_op: Option<Bound<PyDict>> = None;
        let mut errors: Vec<ValLineError> = Vec::new();
        // the fields set, in validation order (only returned if there are no errors)
        let mut fields_set = FieldsSetBuilder::new();
        let names = |index: usize| self.fields[index].name.as_py_str().bind(py);

        let validate_by_alias = state.validate_by_alias_or(self.validate_by_alias);
        let validate_by_name = state.validate_by_name_or(self.validate_by_name);
        let lookup_type = LookupType::from_bools(validate_by_alias, validate_by_name)?;

        // we only care about which keys have been used if we're iterating over the object for extra after
        // the first pass
        let mut used_keys: Option<UsedKeys> = if extra_behavior == ExtraBehavior::Ignore || dict.is_py_get_attr() {
            None
        } else {
            Some(UsedKeys::with_capacity(self.fields.len()))
        };

        // For an exact dict given to inert fields, the lookups of all the fields in one pass over the dict (see
        // `DictScan`; nothing can modify the dict until the outcomes are used, no user code running meanwhile) --
        // unless the dict has keys that doesn't work for: the field-by-field lookups below then.
        #[cfg(not(any(PyPy, GraalPy, Py_LIMITED_API, Py_GIL_DISABLED)))]
        let mut scanned = ScanResult::new(py);
        #[cfg(not(any(PyPy, GraalPy, Py_LIMITED_API, Py_GIL_DISABLED)))]
        let sequential = !match (self.dict_scan(py), dict.as_py_dict()) {
            (Some(scan), Some(py_dict)) if py_dict.is_exact_instance_of::<PyDict>() && self.inert_cached() => {
                scan.scan(py_dict, lookup_type, &mut scanned)
            }
            _ => false,
        };
        #[cfg(any(PyPy, GraalPy, Py_LIMITED_API, Py_GIL_DISABLED))]
        let sequential = true;

        {
            let state = &mut state.scoped_set_data(Some(model_dict.dict().clone()));
            let state = &mut state.scoped_clear_field_error();

            for (field_index, field) in self.fields.iter().enumerate() {
                let state = &mut state.scoped_set_field_name(Some(field.name.as_py_str().bind(py).clone()));

                let found = if sequential {
                    match field.lookup_path_collection.lookup_in(&dict, lookup_type) {
                        Some((lookup_path, Ok(value))) => Some((lookup_path, value)),
                        Some((_, Err(ValError::LineErrors(line_errors)))) => {
                            for err in line_errors {
                                errors.push(err.with_outer_location(field.name.clone()));
                            }
                            continue;
                        }
                        Some((_, Err(err))) => return Err(err),
                        None => None,
                    }
                } else {
                    #[cfg(not(any(PyPy, GraalPy, Py_LIMITED_API, Py_GIL_DISABLED)))]
                    {
                        (scanned.take(field_index)).map(|(path, value)| {
                            (path.resolve(&field.lookup_path_collection), dict.py_dict_item(value))
                        })
                    }
                    #[cfg(any(PyPy, GraalPy, Py_LIMITED_API, Py_GIL_DISABLED))]
                    {
                        let _ = field_index;
                        unreachable!()
                    }
                };

                if let Some((lookup_path, value)) = found {
                    if let Some(ref mut used_keys) = used_keys {
                        // key is "used" whether or not validation passes, since we want to skip this key in
                        // extra logic either way
                        used_keys.insert(lookup_path.first_item());
                    }

                    match field.validator.validate(py, value.borrow_input(), state) {
                        Ok(value) => {
                            let name = field.name.as_py_str().bind(py);
                            model_dict.set(field_index, name, value.into_bound(py))?;
                            fields_set.add_field(py, field_index, names)?;
                        }
                        Err(e) => {
                            state.has_field_error = true;
                            match e {
                                ValError::Omit => {
                                    if templated {
                                        omitted.push(field_index);
                                    }
                                    continue;
                                }
                                ValError::LineErrors(line_errors) => {
                                    for err in line_errors {
                                        errors.push(lookup_path.apply_error_loc(err, self.loc_by_alias, &field.name));
                                    }
                                }
                                err => return Err(err),
                            }
                        }
                    }
                    continue;
                }

                if let CombinedValidator::WithDefault(with_default) = field.validator.as_ref()
                    && let Some(default) = with_default.plain_default()
                {
                    // (what `default_value()` comes down to below, for the usual `= None` & co. defaults -- in place
                    // in a templated dict already, if it could be)
                    if !model_dict.default_in_place(field_index) {
                        model_dict.set(field_index, field.name.as_py_str().bind(py), default.bind(py).clone())?;
                    }
                    continue;
                }
                match field.validator.default_value(py, Some(&*field.name), state) {
                    Ok(Some(value)) => {
                        // Default value exists, and passed validation if required
                        model_dict.set(field_index, field.name.as_py_str().bind(py), value.into_bound(py))?;
                    }
                    Ok(None) => {
                        // There was no default value
                        state.has_field_error = true;
                        let error_type = ErrorTypeDefaults::Missing;
                        let error_loc = field.lookup_path_collection.error_loc(lookup_type, self.loc_by_alias);
                        errors.push(ValLineError::new_with_full_loc(error_type, input, error_loc));
                    }
                    Err(ValError::Omit) => {
                        if templated {
                            omitted.push(field_index);
                        }
                    }
                    Err(ValError::LineErrors(line_errors)) => {
                        state.has_field_error = true;
                        for err in line_errors {
                            // Note: this will always use the field name even if there is an alias
                            // However, we don't mind so much because this error can only happen if the
                            // default value fails validation, which is arguably a developer error.
                            // We could try to "fix" this in the future if desired.
                            errors.push(err);
                        }
                    }
                    Err(err) => return Err(err),
                }
            }
        }

        let fields_set_count = fields_set.count();
        let fields_set = fields_set.finish(py, &self.derived(py).fields_set_templates, names)?;

        // No pass over a plain dict input for extra items if it would find none, every key -- of the dict as it is
        // now: code run by the validations above may have modified it -- being an exact `str` that some field
        // consumed (see `UsedKeys::cover()`; what the pass gives then: a new empty extra dict)
        let used_keys = match used_keys {
            Some(used_keys) if dict.as_py_dict().is_some_and(|py_dict| used_keys.cover(py_dict)) => {
                if matches!(extra_behavior, ExtraBehavior::Allow) {
                    model_extra_dict_op = Some(PyDict::new(py));
                }
                None
            }
            used_keys => used_keys,
        };

        if let Some(used_keys) = used_keys {
            struct ValidateToModelExtra<'a, 's, 'py> {
                py: Python<'py>,
                used_keys: UsedKeys<'a>,
                errors: &'a mut Vec<ValLineError>,
                fields_set: &'a Bound<'py, PySet>,
                extra_behavior: ExtraBehavior,
                extras_validator: Option<&'a CombinedValidator>,
                extras_keys_validator: Option<&'a CombinedValidator>,
                state: &'a mut ValidationState<'s, 'py>,
            }

            impl<'py, Key, Value> ConsumeIterator<ValResult<(Key, Value)>> for ValidateToModelExtra<'_, '_, 'py>
            where
                Key: BorrowInput<'py> + Clone + Into<LocItem>,
                Value: BorrowInput<'py>,
            {
                type Output = ValResult<Bound<'py, PyDict>>;
                fn consume_iterator(
                    self,
                    iterator: impl Iterator<Item = ValResult<(Key, Value)>>,
                ) -> ValResult<Bound<'py, PyDict>> {
                    let model_extra_dict = PyDict::new(self.py);
                    for item_result in iterator {
                        let (raw_key, value) = item_result?;
                        let raw_key_input = raw_key.borrow_input();
                        // (an exact `str` key -- the norm -- is its own strictly validated form)
                        let validated_key = match raw_key_input
                            .as_python()
                            .and_then(|key| key.cast_exact::<PyString>().ok())
                        {
                            Some(py_str) => Ok(EitherString::Py(py_str.clone())),
                            None => raw_key_input.validate_str(true, false).map(ValidationMatch::into_inner),
                        };
                        let either_str = match validated_key {
                            Ok(k) => k,
                            Err(ValError::LineErrors(line_errors)) => {
                                for err in line_errors {
                                    self.errors.push(
                                        err.with_outer_location(raw_key.clone())
                                            .with_type(ErrorTypeDefaults::InvalidKey),
                                    );
                                }
                                continue;
                            }
                            Err(err) => return Err(err),
                        };
                        let cow = either_str.as_cow()?;
                        if self.used_keys.contains(cow.as_ref()) {
                            continue;
                        }

                        let value = value.borrow_input();
                        // Unknown / extra field
                        match self.extra_behavior {
                            ExtraBehavior::Forbid => {
                                self.errors.push(ValLineError::new_with_loc(
                                    ErrorTypeDefaults::ExtraForbidden,
                                    value,
                                    raw_key.clone(),
                                ));
                            }
                            ExtraBehavior::Ignore => {}
                            ExtraBehavior::Allow => {
                                let py_key = match self.extras_keys_validator {
                                    Some(validator) => {
                                        match validator.validate(self.py, raw_key.borrow_input(), self.state) {
                                            Ok(value) => value.cast_bound::<PyString>(self.py)?.clone(),
                                            Err(ValError::LineErrors(line_errors)) => {
                                                for err in line_errors {
                                                    self.errors.push(err.with_outer_location(raw_key.clone()));
                                                }
                                                continue;
                                            }
                                            Err(err) => return Err(err),
                                        }
                                    }
                                    None => either_str.as_py_string(self.py, self.state.cache_str()),
                                };

                                if let Some(validator) = self.extras_validator {
                                    match validator.validate(self.py, value, self.state) {
                                        Ok(value) => {
                                            model_extra_dict.set_item(&py_key, value)?;
                                            // (a key produced by `extras_keys_validator` hasn't necessarily been
                                            // through a UTF-8 check yet: one that fails it is an error here, as it
                                            // was when the names were collected as Rust strings first)
                                            py_key.to_str()?;
                                            self.fields_set.add(py_key)?;
                                        }
                                        Err(ValError::LineErrors(line_errors)) => {
                                            for err in line_errors {
                                                self.errors.push(err.with_outer_location(raw_key.clone()));
                                            }
                                        }
                                        Err(err) => return Err(err),
                                    }
                                } else {
                                    model_extra_dict
                                        .set_item(&py_key, value.to_object_cached(self.py, self.state.cache_str())?)?;
                                    py_key.to_str()?;
                                    self.fields_set.add(py_key)?;
                                }
                            }
                        }
                    }
                    Ok(model_extra_dict)
                }
            }

            let model_extra_dict = dict.iterate(ValidateToModelExtra {
                py,
                used_keys,
                errors: &mut errors,
                fields_set: &fields_set,
                extra_behavior,
                extras_validator: self.extras_validator.as_deref(),
                extras_keys_validator: self.extras_keys_validator.as_deref(),
                state,
            })??;

            if matches!(extra_behavior, ExtraBehavior::Allow) {
                model_extra_dict_op = Some(model_extra_dict);
            }
        }

        if !errors.is_empty() {
            Err(ValError::LineErrors(errors))
        } else {
            let model_dict = match &*omitted {
                [] => model_dict.into_dict(),
                omitted => self.without_omitted(py, model_dict.dict(), omitted)?,
            };
            state.add_fields_set(fields_set_count);

            // if we have extra=allow, but we didn't create a dict because we were validating
            // from attributes, set it now so __pydantic_extra__ is always a dict if extra=allow
            if matches!(extra_behavior, ExtraBehavior::Allow) && model_extra_dict_op.is_none() {
                model_extra_dict_op = Some(PyDict::new(py));
            }

            Ok((model_dict, model_extra_dict_op, fields_set))
        }
    }

    fn validate_json_by_iteration<'py>(
        &self,
        py: Python<'py>,
        json_input: &JsonValue<'_>,
        json_object: &JsonObject<'_>,
        state: &mut ValidationState<'_, 'py>,
    ) -> ValResult<ValidatedModelFields<'py>> {
        // expect json_input and json_object to be the same thing, just projected
        debug_assert!(matches!(&json_input, JsonValue::Object(j) if Arc::ptr_eq(j, json_object)));

        let extra_behavior = state.extra_behavior_or(self.extra_behavior);
        let validate_by_alias = state.validate_by_alias_or(self.validate_by_alias);
        let validate_by_name = state.validate_by_name_or(self.validate_by_name);
        let lookup_type = LookupType::from_bools(validate_by_alias, validate_by_name)?;

        let mut model_dict = self.new_model_dict(py)?;
        let templated = model_dict.is_templated();
        // the indexes of the fields left out of a templated `model_dict` (see `new_model_dict()`)
        let mut omitted: Vec<usize> = Vec::new();
        let mut field_results: SmallVec<[Option<(LookupFieldInfo, &JsonValue)>; 16]> =
            SmallVec::from_elem(None, self.fields.len());
        let mut errors: Vec<ValLineError> = Vec::new();
        let mut fields_set = FieldsSetBuilder::new();
        let names = |index: usize| self.fields[index].name.as_py_str().bind(py);

        let state = &mut state.scoped_set_data(Some(model_dict.dict().clone()));
        let state = &mut state.scoped_clear_field_error();

        // (only ever asked for with extra='allow')
        let mut model_extra_dict_op: Option<Bound<PyDict>> = None;
        let mut model_extra_dict =
            || -> Bound<'py, PyDict> { model_extra_dict_op.get_or_insert_with(|| PyDict::new(py)).clone() };
        for (key, value) in &**json_object {
            let mut handled = false;
            let key = key.as_ref();
            for (field_info, field_value) in self.lookup.iter_matches(key, value) {
                handled = true;

                if !field_info.matches_lookup(lookup_type) {
                    continue;
                }

                let field_result = &mut field_results[field_info.field_index];

                // later results are preferred unless the existing result has come from a higher priority alias
                if let Some((existing_field_info, _)) = &field_result
                    && existing_field_info
                        .lookup_priority
                        .is_higher_priority_than(&field_info.lookup_priority)
                {
                    continue;
                }

                *field_result = Some((*field_info, field_value));
            }

            if handled {
                continue;
            }

            // Unknown / extra field - we currently only care about these at the top level
            match extra_behavior {
                ExtraBehavior::Forbid => {
                    errors.push(ValLineError::new_with_loc(
                        ErrorTypeDefaults::ExtraForbidden,
                        value,
                        key,
                    ));
                }
                ExtraBehavior::Ignore => {}
                ExtraBehavior::Allow => {
                    let py_key: Bound<'_, PyString> = new_py_string(py, key, state.cache_str());
                    if let Some(validator) = &self.extras_validator {
                        match validator.validate(py, value, state) {
                            Ok(value) => {
                                model_extra_dict().set_item(&py_key, value)?;
                                fields_set.add_extra(py, &py_key, names)?;
                            }
                            Err(ValError::LineErrors(line_errors)) => {
                                for err in line_errors {
                                    errors.push(err.with_outer_location(key));
                                }
                            }
                            Err(err) => return Err(err),
                        }
                    } else {
                        model_extra_dict().set_item(&py_key, value.to_object_cached(py, state.cache_str())?)?;
                        fields_set.add_extra(py, &py_key, names)?;
                    }
                }
            }
        }

        // now that we've iterated over all the keys, we can set the values in the model
        // dict, and try to set defaults for any missing fields

        for (field_index, (field, field_result)) in std::iter::zip(&self.fields, field_results).enumerate() {
            let state = &mut state.scoped_set_field_name(Some(field.name.as_py_str().bind(py).clone()));

            let field_value = if let Some((field_info, field_json_value)) = field_result {
                match field.validator.validate(py, field_json_value, state) {
                    Ok(value) => {
                        fields_set.add_field(py, field_index, names)?;
                        value
                    }
                    Err(ValError::Omit) => {
                        if templated {
                            omitted.push(field_index);
                        }
                        continue;
                    }
                    Err(ValError::LineErrors(line_errors)) => {
                        state.has_field_error = true;
                        // for line errors, apply the actual lookup path used
                        errors.extend(line_errors.into_iter().map(|mut err| {
                            if self.loc_by_alias
                                && let Some(alias_index) = field_info.alias_index()
                            {
                                err = field.lookup_path_collection.by_alias[alias_index].apply_error_loc(
                                    err,
                                    self.loc_by_alias,
                                    &field.name,
                                );
                            } else {
                                err = err.with_outer_location(field.name.clone());
                            }
                            err
                        }));
                        continue;
                    }
                    Err(err) => return Err(err),
                }
            } else {
                if let CombinedValidator::WithDefault(with_default) = field.validator.as_ref()
                    && let Some(default) = with_default.plain_default()
                {
                    // (what `default_value()` comes down to below, for the usual `= None` & co. defaults -- in place
                    // in a templated dict already, if it could be)
                    if !model_dict.default_in_place(field_index) {
                        model_dict.set(field_index, field.name.as_py_str().bind(py), default.bind(py).clone())?;
                    }
                    continue;
                }
                match field.validator.default_value(py, Some(&*field.name), state) {
                    Ok(Some(default_value)) => default_value,
                    Ok(None) => {
                        // There was no default value
                        let error_type = ErrorTypeDefaults::Missing;
                        let error_loc = field.lookup_path_collection.error_loc(lookup_type, self.loc_by_alias);
                        errors.push(ValLineError::new_with_full_loc(error_type, json_input, error_loc));
                        continue;
                    }
                    Err(ValError::Omit) => {
                        if templated {
                            omitted.push(field_index);
                        }
                        continue;
                    }
                    Err(ValError::LineErrors(line_errors)) => {
                        state.has_field_error = true;
                        for err in line_errors {
                            // Note: this will always use the field name even if there is an alias
                            // However, we don't mind so much because this error can only happen if the
                            // default value fails validation, which is arguably a developer error.
                            // We could try to "fix" this in the future if desired.
                            errors.push(err);
                        }
                        continue;
                    }
                    Err(err) => return Err(err),
                }
            };

            model_dict.set(field_index, field.name.as_py_str().bind(py), field_value.into_bound(py))?;
        }

        // (an empty one for extra='allow' without any extra items is added by the caller)

        if !errors.is_empty() {
            return Err(ValError::LineErrors(errors));
        }
        let model_dict = match &*omitted {
            [] => model_dict.into_dict(),
            omitted => self.without_omitted(py, model_dict.dict(), omitted)?,
        };
        let fields_set = fields_set.finish(py, &self.derived(py).fields_set_templates, names)?;

        Ok((model_dict, model_extra_dict_op, fields_set))
    }
}
