use std::borrow::Cow;
use std::string::ToString;
use std::sync::{Arc, OnceLock};

use pyo3::prelude::*;
use pyo3::pybacked::PyBackedStr;
use pyo3::types::{PyDict, PyString};

use smallvec::SmallVec;

use crate::PydanticSerializationUnexpectedValue;
use crate::common::missing_sentinel::get_missing_sentinel_object;
use crate::serializers::SerializationState;
use crate::serializers::errors::unwrap_ser_error;
use crate::serializers::extra::SerCheck;
use crate::serializers::shared::{DoSerialize, SerializeMap, serialize_to_json, serialize_to_python};
use crate::serializers::type_serializers::any::AnySerializer;
use crate::serializers::type_serializers::function::{FunctionPlainSerializer, FunctionWrapSerializer};
use crate::tools::{BuildHashMap, build_map_with_capacity};

use super::computed_fields::ComputedFields;
use super::extra::Extra;
use super::filter::SchemaFilter;
use super::shared::{CombinedSerializer, TypeSerializer};

/// representation of a field for serialization
#[derive(Debug)]
pub(super) struct SerField {
    pub key: PyBackedStr,
    pub alias: Option<PyBackedStr>,
    // None serializer means exclude
    pub serializer: Option<Arc<CombinedSerializer>>,
    /// `serializer` with a `default` wrapper (which only matters for finding out the default) peeled off, for
    /// producing the value without going through it
    pub value_serializer: Option<Arc<CombinedSerializer>>,
    pub required: bool,
    pub serialize_by_alias: Option<bool>,
    pub serialization_exclude_if: Option<Py<PyAny>>,
}

impl_py_gc_traverse!(SerField { serializer });

impl SerField {
    pub fn new(
        key: PyBackedStr,
        alias: Option<PyBackedStr>,
        serializer: Option<Arc<CombinedSerializer>>,
        required: bool,
        serialize_by_alias: Option<bool>,
        serialization_exclude_if: Option<Py<PyAny>>,
    ) -> Self {
        let value_serializer = serializer.as_ref().map(|serializer| match serializer.as_ref() {
            CombinedSerializer::WithDefault(with_default) => with_default.inner().clone(),
            _ => serializer.clone(),
        });
        Self {
            key,
            alias,
            serializer,
            value_serializer,
            required,
            serialize_by_alias,
            serialization_exclude_if,
        }
    }

    pub fn get_key(&self, extra: &Extra) -> &PyBackedStr {
        if extra.serialize_by_alias_or(self.serialize_by_alias)
            && let Some(alias) = &self.alias
        {
            return alias;
        }
        &self.key
    }
}

fn serialization_exclude_if(
    exclude_if_callable: Option<&Py<PyAny>>,
    value: &Bound<'_, PyAny>,
    state: &SerializationState<'_>,
) -> PyResult<bool> {
    if let Some(exclude_if_callable) = exclude_if_callable {
        // (user code about to run: see `JsonTrial`)
        state.user_code_ahead()?;
        let py = value.py();
        let result = exclude_if_callable.call1(py, (value,))?;
        let exclude = result.extract::<bool>(py)?;
        if exclude {
            return Ok(true);
        }
    }
    Ok(false)
}

fn exclude_default<'py>(
    value: &Bound<'py, PyAny>,
    extra: &Extra<'py>,
    serializer: &CombinedSerializer,
) -> PyResult<bool> {
    if extra.exclude_defaults
        && let Some(default) = serializer.get_default(value.py())?
        && value.eq(default)?
    {
        return Ok(true);
    }
    Ok(false)
}

#[derive(Debug, Clone, Eq, PartialEq)]
pub(super) enum FieldsMode {
    // typeddict with no extra items
    SimpleDict,
    // a model - get `__dict__` and `__pydantic_extra__` - `GeneralFieldsSerializer` will get a tuple
    ModelExtra,
    // typeddict with extra items - one dict with extra items
    TypedDictAllow,
}

/// Field name -> index into the `fields` of a `GeneralFieldsSerializer`, for keys that don't turn up in schema order:
/// derived from the fields the first time such a key does turn up (usually never), not at build / import time.
struct NameIndex(OnceLock<Box<BuildHashMap<Box<str>, usize>>>);

impl NameIndex {
    fn get(&self, fields: &[SerField], name: &str) -> Option<usize> {
        let map = self.0.get_or_init(|| {
            let mut map: BuildHashMap<Box<str>, usize> = build_map_with_capacity(fields.len());
            for (index, field) in fields.iter().enumerate() {
                map.insert(Box::from(&*field.key), index);
            }
            Box::new(map)
        });
        map.get(name).copied()
    }
}

impl std::fmt::Debug for NameIndex {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("NameIndex")
    }
}

/// General purpose serializer for fields - used by dataclasses, models and typed_dicts
#[derive(Debug)]
pub struct GeneralFieldsSerializer {
    /// the fields in schema order (unique names), which is normally also the order they come in when serializing
    fields: Vec<SerField>,
    /// see `NameIndex`
    by_name: NameIndex,
    computed_fields: Option<ComputedFields>,
    mode: FieldsMode,
    extra_serializer: Option<Arc<CombinedSerializer>>,
    // isize because we look up filter via `.hash()` which returns an isize
    filter: SchemaFilter<isize>,
    required_fields: usize,
}

impl GeneralFieldsSerializer {
    /// `fields` are given in schema order, under unique names (see `dedup_by_name` otherwise).
    pub(super) fn new(
        fields: Vec<SerField>,
        mode: FieldsMode,
        extra_serializer: Option<Arc<CombinedSerializer>>,
        computed_fields: Option<ComputedFields>,
    ) -> Self {
        let required_fields = fields.iter().filter(|f| f.required).count();
        Self {
            fields,
            by_name: NameIndex(OnceLock::new()),
            mode,
            extra_serializer,
            filter: SchemaFilter::default(),
            computed_fields,
            required_fields,
        }
    }

    /// Whether the value this takes is an `(attrs, extra)` pair (or else just the dict of attributes)
    pub(super) fn takes_model_extra(&self) -> bool {
        self.mode == FieldsMode::ModelExtra
    }

    /// Find the field for a key of the value being serialized.
    ///
    /// Keys nearly always come in schema order and are the very same (interned) `str` objects as the
    /// schema's field names, so first try the field following the previous match by identity, and only
    /// otherwise fall back to extracting the string and looking it up by name.
    ///
    /// Returns the field (if the key names one) and the key as a Python string.
    #[inline]
    fn find_field<'py>(
        &self,
        key: &Bound<'py, PyAny>,
        next_index: &mut usize,
    ) -> PyResult<(Option<&SerField>, Bound<'py, PyString>)> {
        if let Some(field) = self.fields.get(*next_index)
            && field.key.as_py_str().as_ptr() == key.as_ptr()
        {
            *next_index += 1;
            // SAFETY: the key is the field name object itself, which is known to be a `str`
            let key_str = unsafe { key.cast_unchecked::<PyString>() }.clone();
            return Ok((Some(field), key_str));
        }
        self.find_field_by_name(key, next_index)
    }

    #[inline(never)]
    fn find_field_by_name<'py>(
        &self,
        key: &Bound<'py, PyAny>,
        next_index: &mut usize,
    ) -> PyResult<(Option<&SerField>, Bound<'py, PyString>)> {
        let key_str = key.cast::<PyString>()?;
        match self.by_name.get(&self.fields, key_str.to_str()?) {
            Some(index) => {
                *next_index = index + 1;
                Ok((Some(&self.fields[index]), key_str.clone()))
            }
            None => Ok((None, key_str.clone())),
        }
    }

    fn extract_dicts<'a>(&self, value: &Bound<'a, PyAny>) -> Option<(Bound<'a, PyDict>, Option<Bound<'a, PyDict>>)> {
        match self.mode {
            FieldsMode::ModelExtra => value.extract().ok(),
            _ => {
                if let Ok(main_dict) = value.cast::<PyDict>() {
                    Some((main_dict.clone(), None))
                } else {
                    None
                }
            }
        }
    }

    fn serialize<'py, S: DoSerialize>(
        &self,
        value: &Bound<'py, PyAny>,
        state: &mut SerializationState<'py>,
        do_serialize: S,
    ) -> Result<S::Ok, S::Error> {
        let Some((main_dict, extra_dict)) = self.extract_dicts(value) else {
            return do_serialize.serialize_fallback(self.get_name(), value, state);
        };

        let mut items = DictItems::new();
        self.serialize_iterators(
            &get_model(state)?,
            dict_items(&main_dict, &mut items),
            extra_dict.into_iter().flatten().map(Ok),
            state,
            do_serialize,
        )
    }

    /// Serialize from two iterators - one for the main fields, one for extra fields. Order of iteration is preserved.
    ///
    /// It is assumed that the iterators do not yield duplicate keys (the check logic will be incorrect if duplicates are present)
    pub(crate) fn serialize_iterators<'py, S: DoSerialize>(
        &self,
        model: &Bound<'py, PyAny>,
        main_iter: impl Iterator<Item = PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>)>>,
        extras_iter: impl Iterator<Item = PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>)>>,
        state: &mut SerializationState<'py>,
        do_serialize: S,
    ) -> Result<S::Ok, S::Error> {
        let py = model.py();
        let mut map = do_serialize.serialize_map()?;
        let mut used_req_fields: usize = 0;
        let missing_sentinel = get_missing_sentinel_object(py);

        let extras_serializer = self
            .extra_serializer
            .as_ref()
            // If using `serialize_as_any`, extras are always inferred
            .filter(|_| !state.extra.serialize_as_any)
            .unwrap_or_else(|| AnySerializer::get());

        let mut next_index = 0;
        {
            // (the field name and include / exclude are set field by field in here, and back to what they were
            // from here on)
            let state = &mut state.scoped_fields();
            for result in main_iter {
                let (key, value) = result?;
                let (op_field, key_str) = self.find_field(&key, &mut next_index)?;

                if let Some(field) = op_field {
                    if field.required {
                        used_req_fields += 1;
                    }
                    // if field excluded at schema level, this is the cheapest exclusion
                    let (Some(serializer), Some(value_serializer)) =
                        (field.serializer.as_ref(), field.value_serializer.as_ref())
                    else {
                        continue;
                    };
                    // filtering on the keys (by the include / exclude the fields got, not the previous field's)
                    let Some(next_include_exclude) = self.filter.key_filter_in(&key, state.fields_include_exclude())?
                    else {
                        continue;
                    };
                    // filtering on the value (nothing in there looks at the current field name, which is thus
                    // only set once it serializes)
                    if (state.extra.exclude_none && value.is_none()) || value.is(missing_sentinel) {
                        continue;
                    }
                    let serializer = if field.serialization_exclude_if.is_none()
                        && !state.extra.exclude_defaults
                        && !state.extra.serialize_as_any
                    {
                        // (by far the most common case of what follows)
                        value_serializer
                    } else if let Some(serializer) =
                        self.prepare_value_slow(&value, field, serializer, value_serializer, state)?
                    {
                        serializer
                    } else {
                        continue;
                    };

                    state.enter_field(key_str, next_include_exclude);
                    map.serialize_entry_string_key(field.get_key(&state.extra), &value, serializer, state)?;
                } else if self.mode == FieldsMode::TypedDictAllow {
                    // (an extra item in between: filtered like the fields as a whole, under its own name)
                    let fields_include_exclude = state.fields_include_exclude().clone();
                    state.enter_field(key_str, fields_include_exclude);
                    let key_str = backed_str(&key)?;
                    self.serialize_extra(&key_str, &value, state, missing_sentinel, extras_serializer, &mut map)?;
                } else if state.check == SerCheck::Strict {
                    return Err(unexpected_field(&backed_str(&key)?, model).into());
                }
            }
        }

        if state.check.enabled() && self.required_fields > used_req_fields {
            return Err(incorrect_field_count(self.required_fields, used_req_fields, model, state).into());
        }

        for result in extras_iter {
            let (key, value) = result?;
            self.serialize_extra(
                &key.extract()?,
                &value,
                state,
                missing_sentinel,
                extras_serializer,
                &mut map,
            )?;
        }

        if let Some(computed_fields) = &self.computed_fields {
            computed_fields.serialize(model, &mut map, &self.filter, state, missing_sentinel)?;
        }

        map.end()
    }

    /// The rest of choosing the serializer to use for a field once the common exclusions (schema level, key
    /// filter, `exclude_none`, unset) are through: the `exclude_if` and `exclude_defaults` exclusions (`None` if
    /// excluded) and the `serialize_as_any` logic.
    #[inline(never)]
    fn prepare_value_slow<'s, 'py>(
        &self,
        value: &Bound<'py, PyAny>,
        field: &'s SerField,
        serializer: &'s Arc<CombinedSerializer>,
        value_serializer: &'s Arc<CombinedSerializer>,
        state: &SerializationState<'py>,
    ) -> PyResult<Option<&'s Arc<CombinedSerializer>>> {
        if serialization_exclude_if(field.serialization_exclude_if.as_ref(), value, state)?
            || exclude_default(value, &state.extra, serializer)?
        {
            return Ok(None);
        }

        let serializer = if state.extra.serialize_as_any &&
            // if serialize_as_any is set, we ensure that field serializers are
            // still used, because this would match the `SerializeAsAny` annotation
            // on a field
            !matches!(
                serializer.as_ref(),
                CombinedSerializer::Function(FunctionPlainSerializer {
                    is_field_serializer: true,
                    ..
                }) | CombinedSerializer::FunctionWrap(FunctionWrapSerializer {
                    is_field_serializer: true,
                    ..
                })
            ) {
            AnySerializer::get()
        } else {
            // (what `serializer` would delegate to right away, `serialize_as_any` not being set)
            value_serializer
        };

        Ok(Some(serializer))
    }

    fn serialize_extra<'py, Map: SerializeMap>(
        &self,
        key: &PyBackedStr,
        value: &Bound<'py, PyAny>,
        state: &mut SerializationState<'py>,
        missing_sentinel: &Bound<'py, PyAny>,
        extras_serializer: &Arc<CombinedSerializer>,
        map: &mut Map,
    ) -> Result<(), Map::Error> {
        if let Some(next_include_exclude) = self.filter.key_filter(key.as_py_str().bind(value.py()), state)?
            && !exclude_field_by_value(
                value,
                state,
                missing_sentinel,
                // TODO: support `exclude_if` on extra_fields
                None,
            )?
        {
            let state = &mut state.scoped_include_exclude(next_include_exclude);
            map.serialize_entry_string_key(key, value, extras_serializer, state)
        } else {
            // field was excluded
            Ok(())
        }
    }
}

/// Common logic for excluding fields during serialization
pub fn exclude_field_by_value<'py>(
    value: &Bound<'py, PyAny>,
    state: &SerializationState<'py>,
    missing_sentinel: &Bound<'py, PyAny>,
    exclude_if_callable: Option<&Py<PyAny>>,
) -> PyResult<bool> {
    if state.extra.exclude_none && value.is_none() {
        return Ok(true);
    }

    if value.is(missing_sentinel) {
        return Ok(true);
    }

    if serialization_exclude_if(exclude_if_callable, value, state)? {
        return Ok(true);
    }

    Ok(false)
}

impl_py_gc_traverse!(GeneralFieldsSerializer {
    fields,
    computed_fields
});

impl TypeSerializer for GeneralFieldsSerializer {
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
        self.invalid_as_json_key(key, state, "fields")
    }
    fn serde_serialize<'py, S: serde::ser::Serializer>(
        &self,
        value: &Bound<'py, PyAny>,
        serializer: S,
        state: &mut SerializationState<'py>,
    ) -> Result<S::Ok, S::Error> {
        self.serialize(value, state, serialize_to_json(serializer))
            .map_err(unwrap_ser_error)
    }

    fn get_name(&self) -> &'static str {
        "general-fields"
    }
}

/// Keep one field per name: the last one given, in the position of the first -- for fields listed rather than
/// keyed by name in the schema (names hardly ever repeat even then).
pub(super) fn dedup_by_name(fields: &mut Vec<SerField>) {
    let repeats = |fields: &[SerField], i: usize| fields[..i].iter().any(|f| *f.key == *fields[i].key);
    if (1..fields.len()).all(|i| !repeats(fields, i)) {
        return;
    }
    let mut unique: Vec<SerField> = Vec::with_capacity(fields.len());
    for field in fields.drain(..) {
        match unique.iter().position(|f| *f.key == *field.key) {
            Some(index) => unique[index] = field,
            None => unique.push(field),
        }
    }
    *fields = unique;
}

/// (for keys `find_field` has already vetted as strings)
fn backed_str(key: &Bound<'_, PyAny>) -> PyResult<PyBackedStr> {
    PyBackedStr::try_from(key.cast::<PyString>()?.clone())
}

/// Room for the items of a dict being serialized as fields, see `dict_items`: a SmallVec avoids a heap allocation
/// for models with a reasonable number of fields - and it stays where the caller put it (only a small draining
/// iterator gets handed around, not the whole buffer).
pub(super) type DictItems<'py> = SmallVec<[(Bound<'py, PyAny>, Bound<'py, PyAny>); 16]>;

/// The items of `main_dict`, collected into `buffer` up front to prevent a panic on dict mutation while iterating.
pub(super) fn dict_items<'a, 'py>(
    main_dict: &Bound<'py, PyDict>,
    buffer: &'a mut DictItems<'py>,
) -> impl Iterator<Item = PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>)>> + use<'a, 'py> {
    buffer.clear();
    #[cfg(Py_GIL_DISABLED)]
    buffer.extend(main_dict.iter());
    #[cfg(not(Py_GIL_DISABLED))]
    // SAFETY: the GIL is held and nothing that could release it (or touch the dict) runs while collecting; the
    // borrowed entries are turned into owned ones right away
    unsafe {
        let py = main_dict.py();
        let mut pos: pyo3::ffi::Py_ssize_t = 0;
        let mut key: *mut pyo3::ffi::PyObject = std::ptr::null_mut();
        let mut value: *mut pyo3::ffi::PyObject = std::ptr::null_mut();
        while pyo3::ffi::PyDict_Next(main_dict.as_ptr(), &raw mut pos, &raw mut key, &raw mut value) != 0 {
            buffer.push((Bound::from_borrowed_ptr(py, key), Bound::from_borrowed_ptr(py, value)));
        }
    }
    buffer.drain(..).map(Ok)
}

fn get_model<'py>(state: &mut SerializationState<'py>) -> PyResult<Bound<'py, PyAny>> {
    state.model.clone().ok_or_else(|| {
        PydanticSerializationUnexpectedValue::new(
            Some("No model found for fields serialization".to_string()),
            None,
            None,
            None,
        )
        .to_py_err()
    })
}

fn model_type_name(model: &Bound<'_, PyAny>) -> Option<String> {
    model.get_type().name().ok().map(|s| s.to_string())
}

#[cold]
fn unexpected_field(key: &PyBackedStr, model: &Bound<'_, PyAny>) -> PyErr {
    PydanticSerializationUnexpectedValue::new(
        Some(format!("Unexpected field `{key}`")),
        Some(key.as_py_str().clone_ref(model.py())),
        model_type_name(model),
        None,
    )
    .to_py_err()
}

#[cold]
fn incorrect_field_count(
    expected_fields: usize,
    used_fields: usize,
    model: &Bound<'_, PyAny>,
    state: &SerializationState<'_>,
) -> PyErr {
    PydanticSerializationUnexpectedValue::new(
        Some(format!("Expected {expected_fields} fields but got {used_fields}").to_string()),
        state.field_name().map(|name| name.clone().unbind()),
        model_type_name(model),
        Some(model.clone().unbind()),
    )
    .to_py_err()
}
