use std::borrow::Cow;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;

use pyo3::intern;
use pyo3::prelude::*;
use pyo3::pybacked::PyBackedStr;
use pyo3::types::{PyDict, PySet, PyType};

use pyo3::IntoPyObjectExt;

use super::{
    BuildSerializer, CombinedSerializer, ComputedFields, FieldsMode, GeneralFieldsSerializer, ObType, SerCheck,
    SerField, TypeSerializer, infer_json_key, infer_json_key_known,
};
use crate::build_tools::py_schema_err;
use crate::build_tools::{ExtraBehavior, py_schema_error_type};
use crate::common::missing_sentinel::get_missing_sentinel_object;
use crate::definitions::DefinitionsBuilder;
use crate::isinstance::isinstance;
use crate::model_instance::{InstanceAttribute, InstanceAttributes};
use crate::serializers::SerializationState;
use crate::serializers::fields::{DictItems, dict_items};
use crate::serializers::shared::DoSerialize;
use crate::serializers::shared::serialize_to_json;
use crate::serializers::shared::serialize_to_python;
use crate::serializers::type_serializers::any::AnySerializer;
use crate::serializers::type_serializers::function::FunctionPlainSerializer;
use crate::serializers::type_serializers::function::FunctionWrapSerializer;
use crate::tools::SchemaDict;
use crate::tools::root_field_py_str;

pub struct ModelFieldsBuilder;

impl BuildSerializer for ModelFieldsBuilder {
    const EXPECTED_TYPE: &'static str = "model-fields";

    fn build(
        schema: &Bound<'_, PyDict>,
        config: Option<&Bound<'_, PyDict>>,
        definitions: &mut DefinitionsBuilder<Arc<CombinedSerializer>>,
    ) -> PyResult<Arc<CombinedSerializer>> {
        let py = schema.py();

        let fields_mode = match has_extra(schema, config)? {
            true => FieldsMode::ModelExtra,
            false => FieldsMode::SimpleDict,
        };

        let fields_dict: Bound<'_, PyDict> = schema.get_as_req(intern!(py, "fields"))?;
        let mut fields = Vec::with_capacity(fields_dict.len());

        let extra_serializer = match (schema.get_item(intern!(py, "extras_schema"))?, &fields_mode) {
            (Some(v), FieldsMode::ModelExtra) => Some(CombinedSerializer::build(&v.extract()?, config, definitions)?),
            (Some(_), _) => return py_schema_err!("extras_schema can only be used if extra_behavior=allow"),
            (_, _) => None,
        };

        let serialize_by_alias = config.get_as(intern!(py, "serialize_by_alias"))?;

        for (key, value) in fields_dict {
            let key: PyBackedStr = key.extract()?;
            let field_info = value.cast()?;

            if field_info.get_as(intern!(py, "serialization_exclude"))? == Some(true) {
                fields.push(SerField::new(key, None, None, true, serialize_by_alias, None));
            } else {
                let alias = field_info.get_as(intern!(py, "serialization_alias"))?;
                let serialization_exclude_if: Option<Py<PyAny>> =
                    field_info.get_as(intern!(py, "serialization_exclude_if"))?;
                let schema = field_info.get_as_req(intern!(py, "schema"))?;
                let serializer = CombinedSerializer::build(&schema, config, definitions)
                    .map_err(|e| py_schema_error_type!("Field `{key}`:\n  {e}"))?;

                fields.push(SerField::new(
                    key,
                    alias,
                    Some(serializer),
                    true,
                    serialize_by_alias,
                    serialization_exclude_if,
                ));
            }
        }

        let computed_fields = ComputedFields::new(schema, config, definitions)?;

        Ok(Arc::new(
            GeneralFieldsSerializer::new(fields, fields_mode, extra_serializer, computed_fields).into(),
        ))
    }
}

pub struct ModelSerializer {
    class: Py<PyType>,
    /// The accessors of the per-instance attributes of (exact) instances of `class`.
    instance_attributes: InstanceAttributes,
    serializer: Arc<CombinedSerializer>,
    has_extra: bool,
    root_model: bool,
    name: String,
    /// Whether a JSON trial (see there) of this serializer once had to be called off (so that it isn't tried again)
    json_trial_futile: AtomicBool,
}

// (what `#[derive(Debug)]` would produce, minus the `instance_attributes` cache)
#[allow(clippy::missing_fields_in_debug)]
impl std::fmt::Debug for ModelSerializer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        crate::tools::debug_struct(
            f,
            "ModelSerializer",
            &[
                ("class", &self.class),
                ("serializer", &self.serializer),
                ("has_extra", &self.has_extra),
                ("root_model", &self.root_model),
                ("name", &self.name),
            ],
        )
    }
}

impl BuildSerializer for ModelSerializer {
    const EXPECTED_TYPE: &'static str = "model";

    fn build(
        schema: &Bound<'_, PyDict>,
        _config: Option<&Bound<'_, PyDict>>,
        definitions: &mut DefinitionsBuilder<Arc<CombinedSerializer>>,
    ) -> PyResult<Arc<CombinedSerializer>> {
        let py = schema.py();

        // models ignore the parent config and always use the config from this model
        let config = schema.get_as(intern!(py, "config"))?;

        let class: Py<PyType> = schema.get_as_req(intern!(py, "cls"))?;
        let sub_schema = schema.get_as_req(intern!(py, "schema"))?;
        let serializer = CombinedSerializer::build(&sub_schema, config.as_ref(), definitions)?;
        let root_model = schema.get_as(intern!(py, "root_model"))?.unwrap_or(false);
        let name = class.bind(py).getattr(intern!(py, "__name__"))?.extract()?;

        Ok(CombinedSerializer::Model(Self {
            instance_attributes: InstanceAttributes::new(&class),
            class,
            serializer,
            has_extra: has_extra(schema, config.as_ref())?,
            root_model,
            name,
            json_trial_futile: AtomicBool::new(false),
        })
        .into())
    }
}

fn has_extra(schema: &Bound<'_, PyDict>, config: Option<&Bound<'_, PyDict>>) -> PyResult<bool> {
    let py = schema.py();
    let extra_behaviour = ExtraBehavior::from_schema_or_config(py, schema, config, ExtraBehavior::Ignore)?;
    Ok(matches!(extra_behaviour, ExtraBehavior::Allow))
}

impl ModelSerializer {
    /// The model class
    pub(crate) fn json_trial_futile(&self) -> &AtomicBool {
        &self.json_trial_futile
    }

    pub(crate) fn class(&self) -> &Py<PyType> {
        &self.class
    }

    fn allow_value(&self, value: &Bound<'_, PyAny>, check: SerCheck) -> PyResult<bool> {
        match check {
            SerCheck::Strict => Ok(value.get_type().is(&self.class)),
            SerCheck::Lax => isinstance(value, self.class.bind(value.py()).as_any()),
            // duck typing: anything with a `__dict__`
            SerCheck::None => Ok(self
                .instance_attributes
                .get_if_set(value, InstanceAttribute::Dict)?
                .is_some()),
        }
    }

    fn allow_value_root_model(&self, value: &Bound<'_, PyAny>, check: SerCheck) -> PyResult<bool> {
        match check {
            SerCheck::Strict => Ok(value.get_type().is(&self.class)),
            SerCheck::Lax | SerCheck::None => isinstance(value, self.class.bind(value.py()).as_any()),
        }
    }

    /// Performs serialization for the model. This handles
    /// - compatibility checks
    /// - extracting the inner value for root models
    /// - applying `serialize_as_any` where needed
    fn serialize<'py, S: DoSerialize>(
        &self,
        value: &Bound<'py, PyAny>,
        state: &mut SerializationState<'py>,
        do_serialize: S,
    ) -> Result<S::Ok, S::Error> {
        if self.root_model {
            return self.serialize_root_model(value, state, do_serialize);
        }

        // Outside of unions the value only has to have a `__dict__` (duck typing), which is then what gets
        // serialized: look it up once for both.
        let py = value.py();
        let dict = if state.check == SerCheck::None {
            match self.instance_attributes.get_if_set(value, InstanceAttribute::Dict)? {
                Some(dict) => dict,
                None => return do_serialize.serialize_fallback(self.get_name(), value, state),
            }
        } else if self.allow_value(value, state.check)? {
            self.instance_attributes.get(value, InstanceAttribute::Dict)?
        } else {
            return do_serialize.serialize_fallback(self.get_name(), value, state);
        };
        let attrs = dict.cast_into::<PyDict>().map_err(PyErr::from)?;
        let attrs = match state.extra.exclude_unset {
            true => self.mask_unset_fields(value, attrs)?,
            false => attrs,
        };
        let model_extra = match self.has_extra {
            true => Some(self.instance_attributes.get(value, InstanceAttribute::Extra)?),
            false => None,
        };

        let state = &mut state.scoped_set(|s| &mut s.model, Some(value.clone()));

        // The fields serializer would just take the `(attrs, extra)` tuple / the dict built below apart again,
        // so as long as it would accept it, hand it the parts directly.
        if let CombinedSerializer::Fields(fields_serializer) = self.serializer.as_ref()
            && fields_serializer.takes_model_extra() == self.has_extra
        {
            let extra_dict = match &model_extra {
                Some(model_extra) => match model_extra.cast::<PyDict>() {
                    Ok(extra_dict) => Some(Some(extra_dict)),
                    Err(_) if model_extra.is_none() => Some(None),
                    // (left to the fields serializer's fallback)
                    Err(_) => None,
                },
                None => Some(None),
            };
            if let Some(extra_dict) = extra_dict {
                let mut items = DictItems::new();
                return fields_serializer.serialize_iterators(
                    value,
                    dict_items(&attrs, &mut items),
                    extra_dict.into_iter().flatten().map(Ok),
                    state,
                    do_serialize,
                );
            }
        }

        let inner_value = match model_extra {
            Some(model_extra) => (attrs, model_extra).into_bound_py_any(py)?,
            None => attrs.into_any(),
        };
        do_serialize.serialize_no_infer(&self.serializer, &inner_value, state)
    }

    fn serialize_root_model<'py, S: DoSerialize>(
        &self,
        value: &Bound<'py, PyAny>,
        state: &mut SerializationState<'py>,
        do_serialize: S,
    ) -> Result<S::Ok, S::Error> {
        if !self.allow_value_root_model(value, state.check)? {
            return do_serialize.serialize_fallback(self.get_name(), value, state);
        }

        let root_field = root_field_py_str(value.py());
        let root = value.getattr(root_field)?;

        // for root models, `serialize_as_any` may apply unless a `field_serializer` is used
        let serializer = if state.extra.serialize_as_any
            && !matches!(
                self.serializer.as_ref(),
                CombinedSerializer::Function(FunctionPlainSerializer {
                    is_field_serializer: true,
                    ..
                }) | CombinedSerializer::FunctionWrap(FunctionWrapSerializer {
                    is_field_serializer: true,
                    ..
                }),
            ) {
            AnySerializer::get()
        } else {
            &self.serializer
        };

        let state = &mut state.scoped_set_field_name(Some(root_field.clone()));
        let state = &mut state.scoped_set(|s| &mut s.model, Some(value.clone()));
        do_serialize.serialize_no_infer(serializer, &root, state)
    }

    /// The field values to serialize under `exclude_unset`, given the model's `__dict__`: any fields not in
    /// `__pydantic_fields_set__` are masked with the missing sentinel so that the fields serializer will exclude
    /// them from the output. The `GeneralFieldsSerializer` makes sure to exclude the value, so any user-defined
    /// serializer won't be called.
    fn mask_unset_fields<'py>(
        &self,
        model: &Bound<'py, PyAny>,
        attrs: Bound<'py, PyDict>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let py: Python<'_> = model.py();
        let fields_set = self
            .instance_attributes
            .get(model, InstanceAttribute::FieldsSet)?
            .cast_into::<PySet>()?;

        // if nothing actually unset, avoid copying the dict
        let mut new_attrs = None;
        let mut missing_sentinel = None;

        for key in attrs.keys() {
            if !fields_set.contains(&key)? {
                let missing_sentinel = missing_sentinel.get_or_insert_with(|| get_missing_sentinel_object(py));
                let new_attrs = match &new_attrs {
                    Some(new_attrs) => new_attrs,
                    None => new_attrs.insert(attrs.copy()?),
                };
                new_attrs.set_item(key, missing_sentinel.to_owned())?;
            }
        }

        Ok(new_attrs.unwrap_or(attrs))
    }
}

impl_py_gc_traverse!(ModelSerializer { class, serializer });

impl TypeSerializer for ModelSerializer {
    // (kept out of the `CombinedSerializer` dispatch, which stays a thin switch that way)
    #[inline(never)]
    fn to_python<'py>(&self, value: &Bound<'py, PyAny>, state: &mut SerializationState<'py>) -> PyResult<Py<PyAny>> {
        self.serialize(value, state, serialize_to_python(value.py()))
    }
    fn json_key<'a, 'py>(
        &self,
        key: &'a Bound<'py, PyAny>,
        state: &mut SerializationState<'py>,
    ) -> PyResult<Cow<'a, str>> {
        // FIXME: root model in json key position should serialize as inner value?
        if self.allow_value(key, state.check)? {
            infer_json_key_known(ObType::PydanticSerializable, key, state)
        } else {
            state.warn_fallback_py(&self.name, key)?;
            infer_json_key(key, state)
        }
    }
    fn serde_serialize<'py, S: serde::ser::Serializer>(
        &self,
        value: &Bound<'py, PyAny>,
        serializer: S,
        state: &mut SerializationState<'py>,
    ) -> Result<S::Ok, S::Error> {
        self.serialize(value, state, serialize_to_json(serializer))
            .map_err(|e| e.0)
    }

    fn get_name(&self) -> &str {
        &self.name
    }

    fn retry_with_lax_check(&self) -> bool {
        true
    }
}
