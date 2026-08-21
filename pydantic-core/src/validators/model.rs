use std::ptr::null_mut;
use std::sync::Arc;

use pyo3::exceptions::PyTypeError;
use pyo3::pybacked::PyBackedStr;
use pyo3::types::{PyDict, PySet, PyString, PyTuple, PyType};
use pyo3::{BoundObject, IntoPyObjectExt, ffi};
use pyo3::{intern, prelude::*};

use super::function::convert_err;
use super::model_fields::ModelFieldsValidator;
use super::validation_state::Exactness;
use super::{
    BuildValidator, CombinedValidator, DefinitionsBuilder, Extra, ValidationState, Validator, build_validator,
};
use crate::PydanticUndefinedType;
use crate::build_tools::py_schema_err;
use crate::errors::{ErrorType, ErrorTypeDefaults, ValError, ValResult};
use crate::input::{Input, input_as_python_instance, py_error_on_minusone};
use crate::isinstance::has_plain_instancecheck;
use crate::model_instance::{InstanceAttribute, InstanceAttributes};
use crate::schema_keys::{BuildConfig, ConfigKey, SchemaKeys};
use crate::tools::{ROOT_FIELD, SchemaDict, py_err, root_field_py_str};

#[derive(Debug, Clone)]
pub(super) enum Revalidate {
    Always,
    Never,
    SubclassInstances,
}

impl Revalidate {
    pub fn from_str(s: Option<&str>) -> PyResult<Self> {
        match s {
            Some("always") => Ok(Self::Always),
            Some("never") | None => Ok(Self::Never),
            Some("subclass-instances") => Ok(Self::SubclassInstances),
            Some(s) => py_schema_err!("Invalid revalidate_instances value: {s}"),
        }
    }

    pub fn should_revalidate(&self, input: &Bound<'_, PyAny>, class: &Bound<'_, PyType>) -> bool {
        match self {
            Revalidate::Always => true,
            Revalidate::Never => false,
            Revalidate::SubclassInstances => !input.is_exact_instance(class),
        }
    }
}

pub struct ModelValidator {
    revalidate: Revalidate,
    validator: Arc<CombinedValidator>,
    class: Py<PyType>,
    /// The accessors of the per-instance attributes of (exact) instances of `class`.
    instance_attributes: InstanceAttributes,
    generic_origin: Option<Py<PyType>>,
    post_init: Option<Py<PyString>>,
    frozen: bool,
    custom_init: bool,
    root_model: bool,
    undefined: Py<PyAny>,
    name: String,
}

// (what `#[derive(Debug)]` would produce, minus the `instance_attributes` cache)
#[allow(clippy::missing_fields_in_debug)]
impl std::fmt::Debug for ModelValidator {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        crate::tools::debug_struct(
            f,
            "ModelValidator",
            &[
                ("revalidate", &self.revalidate),
                ("validator", &self.validator),
                ("class", &self.class),
                ("generic_origin", &self.generic_origin),
                ("post_init", &self.post_init),
                ("frozen", &self.frozen),
                ("custom_init", &self.custom_init),
                ("root_model", &self.root_model),
                ("undefined", &self.undefined),
                ("name", &self.name),
            ],
        )
    }
}

impl BuildValidator for ModelValidator {
    const EXPECTED_TYPE: &'static str = "model";

    fn build(
        schema: &Bound<'_, PyDict>,
        _config: Option<&Bound<'_, PyDict>>,
        definitions: &mut DefinitionsBuilder<Arc<CombinedValidator>>,
    ) -> PyResult<Arc<CombinedValidator>> {
        let py = schema.py();
        let schema = &SchemaKeys::new_typed(schema, definitions)?;
        // models ignore the parent config and always use the config from this model
        let config_dict: Option<Bound<'_, PyDict>> = schema.get_as(intern!(py, "config"))?;
        let config = BuildConfig::new(config_dict.as_ref(), definitions);

        let class: Bound<'_, PyType> = schema.get_as_req(intern!(py, "cls"))?;
        // (items used further down looked up early, and `ref` / `metadata` — not used here — accounted for, so that
        // for the usual model node all the optional keys are known to be absent by the time they are asked for)
        let custom_init = schema.get_item(intern!(py, "custom_init"))?;
        let root_model = schema.get_item(intern!(py, "root_model"))?;
        let sub_schema = schema.get_item(intern!(py, "schema"))?;
        schema.contains(intern!(py, "ref"))?;
        schema.contains(intern!(py, "metadata"))?;
        let generic_origin: Option<Bound<'_, PyType>> = schema.get_as(intern!(py, "generic_origin"))?;
        let sub_schema = SchemaKeys::required(sub_schema, intern!(py, "schema"))?;
        let validator = build_validator(&sub_schema, config_dict.as_ref(), definitions)?;
        let name = class.getattr(intern!(py, "__name__"))?.extract()?;
        #[cfg(all(Py_3_12, not(any(PyPy, GraalPy, Py_LIMITED_API, Py_GIL_DISABLED))))]
        crate::model_class_call::install(&class);
        // SAFETY: a valid type object, and the GIL is held
        #[cfg(not(any(PyPy, GraalPy, Py_LIMITED_API)))]
        if unsafe { crate::model_setattr::install(class.as_type_ptr()) } == -1 {
            return Err(PyErr::fetch(py));
        }

        Ok(CombinedValidator::Model(Self {
            revalidate: Revalidate::from_str(
                schema
                    .get_as_or_config::<Bound<'_, PyString>>(
                        intern!(py, "revalidate_instances"),
                        config,
                        ConfigKey::RevalidateInstances,
                    )?
                    .as_ref()
                    .map(|s| s.to_str())
                    .transpose()?,
            )?,
            validator,
            instance_attributes: InstanceAttributes::new(class.as_unbound()),
            class: class.into(),
            generic_origin: generic_origin.map(std::convert::Into::into),
            post_init: schema.get_as(intern!(py, "post_init"))?,
            frozen: schema.get_as(intern!(py, "frozen"))?.unwrap_or(false),
            custom_init: custom_init.map(|v| v.extract()).transpose()?.unwrap_or(false),
            root_model: root_model.map(|v| v.extract()).transpose()?.unwrap_or(false),
            undefined: PydanticUndefinedType::get(py).clone_ref(schema.py()).into_any(),
            // Get the class's `__name__`, not using `class.qualname()`
            name,
        })
        .into())
    }
}

impl_py_gc_traverse!(ModelValidator {
    class,
    generic_origin,
    validator
});

impl Validator for ModelValidator {
    fn validate<'py>(
        &self,
        py: Python<'py>,
        input: &(impl Input<'py> + ?Sized),
        state: &mut ValidationState<'_, 'py>,
    ) -> ValResult<Py<PyAny>> {
        if let Some(self_instance) = state.self_instance {
            // in the case that self_instance is Some, we're calling validation from within `BaseModel.__init__`
            return self.validate_init(py, self_instance, input, state);
        }

        let class = self.class.bind(py);
        let generic_origin_class = self.generic_origin.as_ref().map(|go| go.bind(py));

        // if we're in strict mode, we require an exact instance of the class (from python, with JSON an object is ok)
        // if we're not in strict mode, instances subclasses are okay, as well as dicts, mappings, from attributes etc.
        // if the input is an instance of the class, we "revalidate" it - e.g. we extract and reuse `__pydantic_fields_set__`
        // but use from attributes to create a new instance of the model field type
        let (py_instance_input, force_revalidate): (Option<&Bound<'_, PyAny>>, bool) =
            match input_as_python_instance(input, class) {
                Some(x) => (Some(x), false),
                None => {
                    // if the model has a generic origin, we allow input data to be instances of the generic origin rather than the class,
                    // as cases like isinstance(SomeModel[Int], SomeModel[Any]) fail the isinstance check, but are valid, we just have to enforce
                    // that the data is revalidated, hence we set force_revalidate to true
                    if let Some(generic_origin) = generic_origin_class {
                        match input_as_python_instance(input, generic_origin) {
                            Some(x) => (Some(x), true),
                            None => (None, false),
                        }
                    } else {
                        (None, false)
                    }
                }
            };

        if let Some(py_input) = py_instance_input {
            if self.revalidate.should_revalidate(py_input, class) || force_revalidate {
                let fields_set = self.instance_attributes.get(py_input, InstanceAttribute::FieldsSet)?;
                if self.root_model {
                    let inner_input = py_input.getattr(root_field_py_str(py))?;
                    self.validate_construct(py, &inner_input, Some(&fields_set), state)
                } else {
                    // get dict here so from_attributes logic doesn't apply
                    let dict = self.instance_attributes.get(py_input, InstanceAttribute::Dict)?;
                    let model_extra = self.instance_attributes.get(py_input, InstanceAttribute::Extra)?;

                    let inner_input = if PyAnyMethods::is_none(&model_extra) {
                        dict
                    } else {
                        let full_model_dict = dict.cast::<PyDict>()?.copy()?;
                        full_model_dict.update(model_extra.cast()?)?;
                        full_model_dict.into_any()
                    };
                    self.validate_construct(py, &inner_input, Some(&fields_set), state)
                }
            } else {
                Ok(input.to_object_cached(py, state.cache_str())?.unbind())
            }
        } else {
            // Having to construct a new model is not an exact match
            state.floor_exactness(Exactness::Strict);
            self.validate_construct(py, input, None, state)
        }
    }

    fn validate_assignment<'py>(
        &self,
        py: Python<'py>,
        model: &Bound<'py, PyAny>,
        field_name: &PyBackedStr,
        field_value: &Bound<'py, PyAny>,
        state: &mut ValidationState<'_, 'py>,
    ) -> ValResult<Py<PyAny>> {
        if self.frozen {
            return Err(ValError::new(ErrorTypeDefaults::FrozenInstance, field_value));
        } else if self.root_model {
            if field_name != ROOT_FIELD {
                return Err(ValError::new_with_loc(
                    ErrorType::NoSuchAttribute {
                        attribute: field_name.to_string(),
                        context: None,
                    },
                    field_value,
                    field_name.to_string(),
                ));
            }
            let root_field = root_field_py_str(py);
            let state = &mut state.scoped_set_field_name(Some(root_field.clone()));
            let output = self.validator.validate(py, field_value, state)?;

            force_setattr(py, model, root_field, output)?;
            return Ok(model.into_py_any(py)?);
        }
        let old_dict = self
            .instance_attributes
            .get(model, InstanceAttribute::Dict)?
            .cast_into::<PyDict>()?;

        let input_dict = old_dict.copy()?;
        if let Ok(old_extra) = self
            .instance_attributes
            .get(model, InstanceAttribute::Extra)?
            .cast::<PyDict>()
        {
            input_dict.update(old_extra.as_mapping())?;
        }
        input_dict.set_item(field_name, field_value)?;

        let output = self
            .validator
            .validate_assignment(py, input_dict.as_any(), field_name, field_value, state)?;

        let (validated_dict, validated_extra, validated_fields_set): (
            Bound<'_, PyDict>,
            Bound<'_, PyAny>,
            Bound<'_, PySet>,
        ) = output.extract(py)?;

        if let Ok(fields_set) = self.instance_attributes.get(model, InstanceAttribute::FieldsSet) {
            let fields_set = fields_set.cast::<PySet>()?;
            for field_name in validated_fields_set {
                fields_set.add(field_name)?;
            }
        }

        self.instance_attributes
            .set(model, InstanceAttribute::Dict, validated_dict.as_any())?;
        self.instance_attributes
            .set(model, InstanceAttribute::Extra, &validated_extra)?;
        Ok(model.into_py_any(py)?)
    }

    fn is_inert(&self, visit: &mut super::InertVisit) -> bool {
        // no hook configured, an instance given as input used as it is after a plain `isinstance()` check, a class
        // whose instantiation (and instances disposal) runs nothing of its own, and an inert inner validation
        !self.custom_init
            && self.post_init.is_none()
            && matches!(self.revalidate, Revalidate::Never)
            && Python::attach(|py| self.class_runs_nothing(py))
            && self.validator.is_inert(visit)
    }

    fn may_quick_reject(&self) -> bool {
        self.validator.may_quick_reject()
    }

    fn quick_reject<'py>(&self, input: &(impl Input<'py> + ?Sized), state: &mut ValidationState<'_, 'py>) -> bool {
        // Going by `validate()`: not within `__init__()`, an input known not to be an instance of the class without
        // asking (or JSON), no `__init__()` to call (`custom_init`): the inner validation of that input decides
        // (`validate_construct()`, for a root model or not).
        if state.self_instance.is_some()
            || self.custom_init
            || (input.as_python().is_some() && !self.known_no_instance(input))
        {
            return false;
        }
        if self.validator.quick_reject(input, state) {
            // (as done on that path)
            state.floor_exactness(Exactness::Strict);
            true
        } else {
            false
        }
    }

    fn tag_model(&self) -> Option<&ModelValidator> {
        Some(self)
    }

    fn get_name(&self) -> &str {
        &self.name
    }
}

/// Whether `input` is known not to be an instance of `class` without an `isinstance()` call: it is an exact `dict`
/// -- by far the most common model input, an instance of nothing but `dict` and `object` -- and `isinstance()`
/// checks against `class` are plain ones (see `isinstance::has_plain_instancecheck()`).
fn plain_dict_no_instance(input: &Bound<'_, PyAny>, class: &Bound<'_, PyType>) -> bool {
    input.is_exact_instance_of::<PyDict>() && has_plain_instancecheck(class)
}

/// Whether instantiating `class` the way `create_class()` does, discarding such an instance, and checking objects
/// against the class are known to succeed and run nothing but the interpreter's generic machinery -- as the class
/// is right now: `__new__()` is `object`'s and the class isn't abstract (the one thing `object.__new__()` raises
/// for, given no arguments), there is no `__del__()`, and `isinstance()` is `type.__instancecheck__()` (see
/// `has_plain_instancecheck()`).
#[cfg(not(any(PyPy, GraalPy, Py_LIMITED_API)))]
fn class_runs_nothing(class: &Bound<'_, PyType>) -> bool {
    // SAFETY: reading slots of valid type objects (with the GIL held)
    unsafe {
        let tp = class.as_type_ptr();
        let object_tp = std::ptr::addr_of!(ffi::PyBaseObject_Type);
        // (C slot functions, compared by address as the interpreter does)
        (*tp).tp_new.map(|f| f as *const std::ffi::c_void) == (*object_tp).tp_new.map(|f| f as *const std::ffi::c_void)
            && (*tp).tp_flags & ffi::Py_TPFLAGS_IS_ABSTRACT == 0
            && (*tp).tp_finalize.is_none()
            && (*tp).tp_del.is_none()
            && has_plain_instancecheck(class)
    }
}

#[cfg(any(PyPy, GraalPy, Py_LIMITED_API))]
fn class_runs_nothing(_class: &Bound<'_, PyType>) -> bool {
    false
}

impl ModelValidator {
    /// For a union's `TagIndex`: the fields validator whose `tag_probe()` this validator's `quick_reject()` comes down
    /// to, up to what `tag_reject()` checks (see `quick_reject()`: no `__init__()` to call, and the inner validation
    /// of the input being that of the fields, root model or not).
    pub fn tag_fields(&self) -> Option<&ModelFieldsValidator> {
        match &*self.validator {
            CombinedValidator::ModelFields(fields) if !self.custom_init => Some(fields),
            _ => None,
        }
    }

    /// For a union's `TagIndex`: `quick_reject()`, given that the fields validator rejects the input as far as its
    /// `tag_probe()` goes, instead of asking it.
    pub fn tag_reject<'py>(&self, input: &(impl Input<'py> + ?Sized), state: &mut ValidationState<'_, 'py>) -> bool {
        self.skip(input, state, |_, _| true)
    }

    /// For a union's dominated members: the most a validation of an input that isn't an instance may add to
    /// `state.fields_set_count` per counting, if simple to bound (see `ModelFieldsValidator::max_fields_set()` and
    /// `fields_set_countings()`).
    pub fn max_fields_set(&self) -> Option<usize> {
        self.tag_fields()?.max_fields_set()
    }

    /// For a union: whether to skip the (inert) validation of this input by this member, which can't come out best
    /// (its `max_fields_set()` being less than the fields set count of the best one so far) -- unless `validate()`
    /// could come to something else than validating the fields of a plain dict / JSON object without an exception
    /// (as for `quick_reject()`) or that maximum doesn't hold; the state is then left as `validate()` would leave it
    /// (up to `exactness`).
    ///
    /// Unlike a member rejected in advance, this one would presumably validate, i.e. get instantiated (and that
    /// instance discarded): whatever `is_inert()` said when the union first asked -- which it keeps -- the class must
    /// run nothing on that account as it is *now* (think of a `__del__` or `__new__` assigned to it since), which is
    /// looked at again. (No other class is involved: a member with a nested model has no `max_fields_set()`.)
    pub fn skip_dominated<'py>(
        &self,
        py: Python<'py>,
        input: &(impl Input<'py> + ?Sized),
        state: &mut ValidationState<'_, 'py>,
    ) -> bool {
        self.class_runs_nothing(py) && self.skip(input, state, ModelFieldsValidator::max_fields_set_holds)
    }

    /// `class_runs_nothing()` of the class (and generic origin), see there.
    fn class_runs_nothing(&self, py: Python<'_>) -> bool {
        class_runs_nothing(self.class.bind(py))
            && self
                .generic_origin
                .as_ref()
                .is_none_or(|go| class_runs_nothing(go.bind(py)))
    }

    /// The common part of `tag_reject()` and `skip_dominated()`: going by `validate()` and `quick_reject()`, not
    /// within `__init__()`, an input known not to be an instance of the class without asking (or JSON), no
    /// `__init__()` to call, the fields validation `holds` and can be skipped too; and the effect on the state.
    fn skip<'py>(
        &self,
        input: &(impl Input<'py> + ?Sized),
        state: &mut ValidationState<'_, 'py>,
        holds: impl FnOnce(&ModelFieldsValidator, &ValidationState<'_, 'py>) -> bool,
    ) -> bool {
        let skip = state.self_instance.is_none()
            && (input.as_python().is_none() || self.known_no_instance(input))
            && self
                .tag_fields()
                .is_some_and(|fields| holds(fields, state) && fields.skip(state));
        if skip {
            state.floor_exactness(Exactness::Strict);
        }
        skip
    }

    /// Whether a (Python) input is known not to be an instance of the class or of its generic origin without any
    /// `isinstance()` call, see `plain_dict_no_instance()`.
    fn known_no_instance<'py>(&self, input: &(impl Input<'py> + ?Sized)) -> bool {
        input.as_python().is_some_and(|obj| {
            let py = obj.py();
            plain_dict_no_instance(obj, self.class.bind(py))
                && self
                    .generic_origin
                    .as_ref()
                    .is_none_or(|go| plain_dict_no_instance(obj, go.bind(py)))
        })
    }

    /// here we just call the inner validator, then set attributes on `self_instance`
    fn validate_init<'py>(
        &self,
        py: Python<'py>,
        self_instance: &Bound<'py, PyAny>,
        input: &(impl Input<'py> + ?Sized),
        state: &mut ValidationState<'_, 'py>,
    ) -> ValResult<Py<PyAny>> {
        // we need to set `self_instance` to None for nested validators as we don't want to operate on self_instance
        // anymore
        let state = &mut state.scoped_clear_self_instance();

        if self.root_model {
            let root_field = root_field_py_str(py);
            let state = &mut state.scoped_set_field_name(Some(root_field.clone()));
            let output = self.validator.validate(py, input, state)?;

            let fields_set = if input.as_python().is_some_and(|py_input| py_input.is(&self.undefined)) {
                PySet::empty(py)?
            } else {
                PySet::new(py, [root_field])?
            };
            self.instance_attributes
                .set(self_instance, InstanceAttribute::FieldsSet, fields_set.as_any())?;
            force_setattr(py, self_instance, root_field, &output)?;
        } else {
            let (model_dict, model_extra, fields_set) = self.validate_model_fields(py, input, state)?;
            self.set_instance_attributes(self_instance, &model_dict, &model_extra, &fields_set)?;
        }
        self.call_post_init(py, self_instance.clone(), input, state.extra())
    }

    fn validate_construct<'py>(
        &self,
        py: Python<'py>,
        input: &(impl Input<'py> + ?Sized),
        existing_fields_set: Option<&Bound<'_, PyAny>>,
        state: &mut ValidationState<'_, 'py>,
    ) -> ValResult<Py<PyAny>> {
        if self.custom_init {
            // If we wanted, we could introspect the __init__ signature, and store the
            // keyword arguments and types, and create a validator for them.
            // Perhaps something similar to `validate_call`? Could probably make
            // this work with from_attributes, and would essentially allow you to
            // handle init vars by adding them to the __init__ signature.
            if let Some(kwargs) = input.as_kwargs(py) {
                return self
                    .class
                    .call(py, (), Some(&kwargs))
                    .map_err(|e| convert_err(py, e, input));
            }
        }

        let instance;

        if self.root_model {
            let root_field = root_field_py_str(py);
            let state = &mut state.scoped_set_field_name(Some(root_field.clone()));
            let output = self.validator.validate(py, input, state)?;
            instance = create_class(self.class.bind(py))?;

            let fields_set = if input.as_python().is_some_and(|py_input| py_input.is(&self.undefined)) {
                PySet::empty(py)?
            } else {
                PySet::new(py, [root_field])?
            };
            self.instance_attributes
                .set(&instance, InstanceAttribute::FieldsSet, fields_set.as_any())?;
            force_setattr(py, &instance, root_field, output)?;
        } else {
            let (model_dict, model_extra, val_fields_set) = self.validate_model_fields(py, input, state)?;
            instance = create_bare_instance(self.class.bind(py))?;
            let fields_set = existing_fields_set.unwrap_or(&val_fields_set);
            self.set_instance_attributes(&instance, &model_dict, &model_extra, fields_set)?;
        }
        self.call_post_init(py, instance, input, state.extra())
    }

    /// `object.__setattr__()` of `__dict__`, `__pydantic_extra__`, `__pydantic_private__` (`None`) and
    /// `__pydantic_fields_set__` on a new instance, in that order.
    fn set_instance_attributes(
        &self,
        instance: &Bound<'_, PyAny>,
        model_dict: &Bound<'_, PyAny>,
        model_extra: &Bound<'_, PyAny>,
        fields_set: &Bound<'_, PyAny>,
    ) -> PyResult<()> {
        let none = instance.py().None().into_bound(instance.py());
        self.instance_attributes
            .set_all(instance, [model_dict, model_extra, &none, fields_set])
    }

    /// Runs the inner validator, which produces the `(model_dict, model_extra, fields_set)` triple: taken directly
    /// from a `ModelFieldsValidator` (by far the most common case), or unpacked from the Python tuple any other
    /// validator (function wrapping the fields validator, etc.) returns.
    fn validate_model_fields<'py>(
        &self,
        py: Python<'py>,
        input: &(impl Input<'py> + ?Sized),
        state: &mut ValidationState<'_, 'py>,
    ) -> ValResult<(Bound<'py, PyAny>, Bound<'py, PyAny>, Bound<'py, PyAny>)> {
        if let CombinedValidator::ModelFields(fields_validator) = self.validator.as_ref() {
            let (model_dict, model_extra, fields_set) = fields_validator.validate_fields(py, input, state)?;
            let model_extra = match model_extra {
                Some(extra) => extra.into_any(),
                None => py.None().into_bound(py),
            };
            Ok((model_dict.into_any(), model_extra, fields_set.into_any()))
        } else {
            let output = self.validator.validate(py, input, state)?.into_bound(py);
            Ok(output.extract()?)
        }
    }

    fn call_post_init<'py>(
        &self,
        py: Python<'py>,
        instance: Bound<'_, PyAny>,
        input: &(impl Input<'py> + ?Sized),
        extra: &Extra<'_, 'py>,
    ) -> ValResult<Py<PyAny>> {
        if let Some(ref post_init) = self.post_init {
            instance
                .call_method1(post_init.bind(py), (extra.context,))
                .map_err(|e| convert_err(py, e, input))?;
        }
        Ok(instance.into())
    }
}

/// `create_class()` for a model instance whose `__dict__` gets set wholesale right after. The same, except on Python
/// 3.12, where `object.__new__()` also gives the new instance of a class with a managed `__dict__` its initial (empty)
/// inline attribute values -- an allocation which setting `__dict__` then turns into a dict, only to replace it: when
/// `__new__` is `object`'s and the class isn't abstract (all `object_new()` checks with no arguments), allocate the
/// instance through the `tp_alloc` slot directly, as `object_new()` then does, without those values.
#[cfg(all(Py_3_12, not(Py_3_13), not(any(PyPy, GraalPy, Py_LIMITED_API))))]
fn create_bare_instance<'py>(class: &Bound<'py, PyType>) -> PyResult<Bound<'py, PyAny>> {
    // SAFETY: reading slots of valid type objects and calling the allocation slot as `object_new()` does, GIL held
    unsafe {
        let tp = class.as_type_ptr();
        let object_tp = std::ptr::addr_of!(ffi::PyBaseObject_Type);
        if (*tp).tp_new.map(|f| f as *const std::ffi::c_void)
            == (*object_tp).tp_new.map(|f| f as *const std::ffi::c_void)
            && (*tp).tp_flags & ffi::Py_TPFLAGS_IS_ABSTRACT == 0
            && (*tp).tp_flags & ffi::Py_TPFLAGS_MANAGED_DICT != 0
            && let Some(alloc) = (*tp).tp_alloc
        {
            return Bound::from_owned_ptr_or_err(class.py(), alloc(tp, 0));
        }
    }
    create_class(class)
}

#[cfg(not(all(Py_3_12, not(Py_3_13), not(any(PyPy, GraalPy, Py_LIMITED_API)))))]
#[inline]
fn create_bare_instance<'py>(class: &Bound<'py, PyType>) -> PyResult<Bound<'py, PyAny>> {
    create_class(class)
}

/// based on the following but with the second argument of new_func set to an empty tuple as required
/// https://github.com/PyO3/pyo3/blob/d2caa056e9aacc46374139ef491d112cb8af1a25/src/pyclass_init.rs#L35-L77
pub(super) fn create_class<'py>(class: &Bound<'py, PyType>) -> PyResult<Bound<'py, PyAny>> {
    let py = class.py();
    let args = PyTuple::empty(py);
    let raw_type = class.as_type_ptr();
    unsafe {
        // Safety: raw_type is known to be a non-null type object pointer
        match (*raw_type).tp_new {
            // Safety: the result of new_func is guaranteed to be either an owned pointer or null on error returns.
            Some(new_func) => Bound::from_owned_ptr_or_err(
                py,
                // Safety: the non-null pointers are known to be valid, and it's allowed to call tp_new with a
                // null kwargs dict.
                new_func(raw_type, args.as_ptr(), null_mut()),
            ),
            None => py_err!(PyTypeError; "base type without tp_new"),
        }
    }
}

pub(super) fn force_setattr<'py, N, V>(py: Python<'py>, obj: &Bound<'py, PyAny>, attr_name: N, value: V) -> PyResult<()>
where
    N: IntoPyObject<'py>,
    V: IntoPyObject<'py>,
{
    let attr_name = attr_name.into_pyobject_or_pyerr(py)?;
    let value = value.into_pyobject_or_pyerr(py)?;
    unsafe {
        py_error_on_minusone(
            py,
            ffi::PyObject_GenericSetAttr(obj.as_ptr(), attr_name.as_ptr(), value.as_ptr()),
        )
    }
}
