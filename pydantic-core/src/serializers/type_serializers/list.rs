use std::borrow::Cow;
use std::sync::Arc;

use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use pyo3::{ffi, intern};

use pyo3::IntoPyObjectExt;
use serde::ser::SerializeSeq;

use crate::build_tools::composed_name;
use crate::definitions::DefinitionsBuilder;
use crate::serializers::SerializationState;
use crate::tools::SchemaDict;

use super::any::AnySerializer;
use super::{
    BuildSerializer, CombinedSerializer, PydanticSerializer, SchemaFilter, TypeSerializer, infer_serialize,
    infer_to_python, py_err_se_err,
};

#[derive(Debug)]
pub struct ListSerializer {
    item_serializer: Arc<CombinedSerializer>,
    filter: SchemaFilter<usize>,
    name: String,
}

impl BuildSerializer for ListSerializer {
    const EXPECTED_TYPE: &'static str = "list";

    fn build(
        schema: &Bound<'_, PyDict>,
        config: Option<&Bound<'_, PyDict>>,
        definitions: &mut DefinitionsBuilder<Arc<CombinedSerializer>>,
    ) -> PyResult<Arc<CombinedSerializer>> {
        let py = schema.py();
        let item_serializer = match schema.get_as(intern!(py, "items_schema"))? {
            Some(items_schema) => CombinedSerializer::build(&items_schema, config, definitions)?,
            None => AnySerializer::build(schema, config, definitions)?,
        };
        let name = composed_name(Self::EXPECTED_TYPE, &[item_serializer.get_name()], "");
        Ok(Arc::new(
            Self {
                item_serializer,
                filter: SchemaFilter::from_schema(schema)?,
                name,
            }
            .into(),
        ))
    }
}

impl_py_gc_traverse!(ListSerializer { item_serializer });

impl TypeSerializer for ListSerializer {
    // (kept out of the `CombinedSerializer` dispatch, which stays a thin switch that way)
    #[inline(never)]
    fn to_python<'py>(&self, value: &Bound<'py, PyAny>, state: &mut SerializationState<'py>) -> PyResult<Py<PyAny>> {
        match value.cast::<PyList>() {
            Ok(py_list) => {
                let py = value.py();
                let item_serializer = self.item_serializer.as_ref();

                // (the length only matters for mapping negative include / exclude indices)
                let filtering = state.include().is_some() || state.exclude().is_some();
                if !filtering && self.filter.is_empty() {
                    // Nothing to filter by (the state's include / exclude are what an item's would be scoped to
                    // anyway then): every item goes in, straight into a list of the known length - the same
                    // items iterating would yield, i.e. those below both the original and the current length.
                    let len = py_list.len();
                    // SAFETY: a new list of `len` empty slots, each filled exactly once below or else cut off
                    unsafe {
                        let out = Bound::from_owned_ptr_or_err(py, ffi::PyList_New(len as ffi::Py_ssize_t))?;
                        let mut index = 0;
                        while index < len.min(py_list.len()) {
                            let element = py_list.get_item_unchecked(index);
                            let item = item_serializer.to_python(&element, state)?;
                            ffi::PyList_SET_ITEM(out.as_ptr(), index as ffi::Py_ssize_t, item.into_ptr());
                            index += 1;
                        }
                        if index < len {
                            // (the list got shorter while serializing its items)
                            crate::input::py_error_on_minusone(
                                py,
                                ffi::PyList_SetSlice(
                                    out.as_ptr(),
                                    index as ffi::Py_ssize_t,
                                    len as ffi::Py_ssize_t,
                                    std::ptr::null_mut(),
                                ),
                            )?;
                        }
                        return Ok(out.unbind());
                    }
                }
                let mut items = Vec::with_capacity(py_list.len());
                for (index, element) in py_list.iter().enumerate() {
                    let len = match filtering {
                        true => value.len().ok(),
                        false => None,
                    };
                    let op_next = self.filter.index_filter(index, state, len)?;
                    if let Some(next_include_exclude) = op_next {
                        let state = &mut state.scoped_include_exclude(next_include_exclude);
                        items.push(item_serializer.to_python(&element, state)?);
                    }
                }
                items.into_py_any(py)
            }
            Err(_) => {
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
        self.invalid_as_json_key(key, state, Self::EXPECTED_TYPE)
    }
    fn serde_serialize<'py, S: serde::ser::Serializer>(
        &self,
        value: &Bound<'py, PyAny>,
        serializer: S,
        state: &mut SerializationState<'py>,
    ) -> Result<S::Ok, S::Error> {
        match value.cast::<PyList>() {
            Ok(py_list) => {
                let mut seq = serializer.serialize_seq(Some(py_list.len()))?;
                let item_serializer = self.item_serializer.as_ref();

                for (index, element) in py_list.iter().enumerate() {
                    let op_next = self
                        .filter
                        .index_filter(index, state, Some(py_list.len()))
                        .map_err(py_err_se_err)?;
                    if let Some(next_include_exclude) = op_next {
                        let state = &mut state.scoped_include_exclude(next_include_exclude);
                        let item_serialize = PydanticSerializer::new(&element, item_serializer, state);
                        seq.serialize_element(&item_serialize)?;
                    }
                }
                seq.end()
            }
            Err(_) => {
                state.warn_fallback_ser::<S>(self.get_name(), value)?;
                infer_serialize(value, serializer, state)
            }
        }
    }

    fn get_name(&self) -> &str {
        &self.name
    }

    fn retry_with_lax_check(&self) -> bool {
        self.item_serializer.retry_with_lax_check()
    }
}
