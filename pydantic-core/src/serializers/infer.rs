use std::borrow::Cow;
use std::cell::RefCell;

use pyo3::exceptions::PyTypeError;
use pyo3::intern;
use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;
use pyo3::sync::critical_section::with_critical_section;
use pyo3::types::{PyByteArray, PyBytes, PyDict, PyFrozenSet, PyIterator, PyList, PySet, PyString, PyTuple};
use pyo3::types::{PyComplex, PyFloat};

use pyo3::IntoPyObjectExt;
use serde::ser::{Error, Serialize, SerializeMap as _, SerializeSeq, Serializer};
use smallvec::SmallVec;

use crate::input::{EitherTimedelta, Int};
use crate::serializers::SerializationState;
use crate::serializers::errors::unwrap_ser_error;
use crate::serializers::extra::IncludeExclude;
use crate::serializers::shared::DoSerialize;
use crate::serializers::shared::SerializeMap;
use crate::serializers::shared::serialize_to_json;
use crate::serializers::shared::serialize_to_python;
use crate::serializers::type_serializers;
use crate::serializers::type_serializers::any::AnySerializer;
use crate::serializers::type_serializers::format::serialize_via_str;
use crate::tools::{ascii_str_data, py_err, safe_repr};

use super::SchemaSerializer;
use super::config::InfNanMode;
use super::errors::SERIALIZATION_ERR_MARKER;
use super::errors::{PydanticSerializationError, py_err_se_err};
use super::extra::SerMode;
use super::filter::{AnyFilter, SchemaFilter};
use super::ob_type::{NativeType, ObType};

pub(crate) fn infer_to_python<'py>(
    value: &Bound<'py, PyAny>,
    state: &mut SerializationState<'py>,
) -> PyResult<Py<PyAny>> {
    // Direct instances of the JSON-native types - what nearly all of a JSON-like `Any` / `dict[str, Any]`
    // tree is made of - are told apart by their type pointer alone and dealt with right here, to the same
    // effect as the general handling by `ObType` below (which is what anything else gets).
    let lookup = state.extra.ob_type_lookup;
    match lookup.native_type(value) {
        NativeType::Str | NativeType::Int | NativeType::Bool | NativeType::None => {
            return infer_native_scalar(value, state);
        }
        NativeType::Float => {
            if !state.extra.mode.is_json() {
                return Ok(value.clone().unbind());
            }
            // SAFETY: the value is an exact `float`
            let v = unsafe { pyo3::ffi::PyFloat_AS_DOUBLE(value.as_ptr()) };
            if !((v.is_nan() || v.is_infinite()) && state.config.inf_nan_mode == InfNanMode::Null) {
                return infer_native_scalar(value, state);
            }
        }
        NativeType::List => {
            if unfiltered(state) {
                // SAFETY: the value is an exact `list`
                return infer_native_list(unsafe { value.cast_unchecked::<PyList>() }, state);
            }
        }
        NativeType::Dict => {
            if unfiltered(state) {
                // SAFETY: the value is an exact `dict`
                return infer_native_dict(unsafe { value.cast_unchecked::<PyDict>() }, state);
            }
        }
        NativeType::Other => {}
    }
    infer_to_python_known(lookup.get_type(value), value, state)
}

/// `infer_to_python()` of a value handed back as it is without looking into it (an exact `str`, `int`,
/// `bool`, `None`, or a `float` not to be turned into `None`): the recursion guard is skipped for those while
/// that provably changes nothing (see `guard_scalar()`), else they take the general path for exactly its errors
/// and bookkeeping.
#[inline]
fn infer_native_scalar<'py>(value: &Bound<'py, PyAny>, state: &mut SerializationState<'py>) -> PyResult<Py<PyAny>> {
    if guard_scalar(state) {
        return infer_to_python_known(state.extra.ob_type_lookup.get_type(value), value, state);
    }
    Ok(value.clone().unbind())
}

/// `infer_to_python()` of an exact `list` with no include / exclude filtering: what `infer_to_python_known`
/// does for `ObType::List` then, going over the same items as iterating the list would (those below both its
/// original and its current length) but filling in the resulting list directly.
fn infer_native_list<'py>(list: &Bound<'py, PyList>, state: &mut SerializationState<'py>) -> PyResult<Py<PyAny>> {
    let py = list.py();
    let is_json = state.extra.mode.is_json();
    let mut guard = match state.recursion_guard(list.as_any(), INFER_DEF_REF_ID) {
        Ok(guard) => guard,
        Err(e) if is_json => return Err(e),
        // (recursion when serializing to python: the value as is)
        Err(_) => return Ok(list.clone().into_any().unbind()),
    };
    let state = guard.state();
    let len = list.len();
    // SAFETY: a new list of `len` empty slots, each filled exactly once below or else cut off again
    unsafe {
        let out = Bound::from_owned_ptr_or_err(py, pyo3::ffi::PyList_New(len as pyo3::ffi::Py_ssize_t))?;
        let mut index = 0;
        while index < len.min(list.len()) {
            let item = list.get_item_unchecked(index);
            let item = infer_to_python(&item, state)?;
            pyo3::ffi::PyList_SET_ITEM(out.as_ptr(), index as pyo3::ffi::Py_ssize_t, item.into_ptr());
            index += 1;
        }
        if index < len {
            // (the list got shorter while serializing its items)
            crate::input::py_error_on_minusone(
                py,
                pyo3::ffi::PyList_SetSlice(
                    out.as_ptr(),
                    index as pyo3::ffi::Py_ssize_t,
                    len as pyo3::ffi::Py_ssize_t,
                    std::ptr::null_mut(),
                ),
            )?;
        }
        Ok(out.unbind())
    }
}

/// `infer_to_python()` of an exact `dict` with no include / exclude filtering: what `infer_to_python_known`
/// does for `ObType::Dict` then.
fn infer_native_dict<'py>(dict: &Bound<'py, PyDict>, state: &mut SerializationState<'py>) -> PyResult<Py<PyAny>> {
    let py = dict.py();
    let is_json = state.extra.mode.is_json();
    let mut guard = match state.recursion_guard(dict.as_any(), INFER_DEF_REF_ID) {
        Ok(guard) => guard,
        Err(e) if is_json => return Err(e),
        // (recursion when serializing to python: the value as is)
        Err(_) => return Ok(dict.clone().into_any().unbind()),
    };
    let state = guard.state();
    let out = if is_json {
        transform_dict(
            dict,
            state,
            |key, state| {
                // (`AnySerializer::json_key_py_no_infer()`)
                if let Ok(py_str) = key.cast_exact::<PyString>()
                    && py_str.to_str().is_ok()
                {
                    Ok(py_str.clone().into_any())
                } else {
                    Ok(PyString::new(py, &infer_json_key(key, state)?).into_any())
                }
            },
            |value, state| infer_to_python(value, state),
        )?
    } else {
        transform_dict(
            dict,
            state,
            |key, state| Ok(infer_to_python(key, state)?.into_bound(py)),
            |value, state| infer_to_python(value, state),
        )?
    };
    Ok(out.into_any().unbind())
}

// arbitrary ids to identify that we recursed through infer_to_{python,json}_known
// We just need them to be different from definition ref slot ids, which start at 0
const INFER_DEF_REF_ID: usize = usize::MAX;

/// The serialized items of a sequence, collected before the output container is built from them (its length isn't
/// known up front with filtering); short sequences don't need a heap buffer for that.
type Items = SmallVec<[Py<PyAny>; 16]>;

pub(crate) fn infer_to_python_known<'py>(
    ob_type: ObType,
    value: &Bound<'py, PyAny>,
    state: &mut SerializationState<'py>,
) -> PyResult<Py<PyAny>> {
    let py = value.py();

    let is_json = matches!(state.extra.mode, SerMode::Json);

    // Values that are handed back untouched can't take part in a reference cycle (they are never looked
    // into), so going through the recursion guard changes nothing for them -- below its depth limit and as long
    // as it holds no leftover of an earlier failure (see `guard_scalar()`); otherwise they take it like anything
    // else, for exactly its errors and bookkeeping.
    let passthrough = !guard_scalar(state)
        && match state.extra.mode {
            SerMode::Json => matches!(ob_type, ObType::None | ObType::Bool | ObType::Int | ObType::Str),
            _ => !matches!(
                ob_type,
                ObType::Tuple
                    | ObType::List
                    | ObType::Set
                    | ObType::Frozenset
                    | ObType::Dict
                    | ObType::PydanticSerializable
                    | ObType::Dataclass
                    | ObType::Generator
                    | ObType::Complex
                    | ObType::Fraction
                    | ObType::Unknown
            ),
        };
    if passthrough {
        return Ok(value.clone().unbind());
    }
    // likewise an exact (finite, or not to be turned into None) float in JSON mode, which used to be re-created
    if is_json && matches!(ob_type, ObType::Float) && value.is_exact_instance_of::<PyFloat>() && !guard_scalar(state) {
        let v = value.extract::<f64>()?;
        if !((v.is_nan() || v.is_infinite()) && state.config.inf_nan_mode == InfNanMode::Null) {
            return Ok(value.clone().unbind());
        }
    }

    let mut guard = match state.recursion_guard(value, INFER_DEF_REF_ID) {
        Ok(v) => v,
        Err(e) => {
            return if is_json {
                Err(e)
            } else {
                // if recursion is detected by we're serializing to python, we just return the value
                Ok(value.clone().unbind())
            };
        }
    };
    let state = guard.state();

    macro_rules! serialize_seq {
        ($t:ty) => {{
            let state = &mut state.scoped_include_exclude(IncludeExclude::empty());
            value
                .cast::<$t>()?
                .iter()
                .map(|v| infer_to_python(&v, state))
                .collect::<PyResult<Items>>()?
        }};
    }

    macro_rules! serialize_seq_filter {
        ($t:ty) => {{
            let py_seq = value.cast::<$t>()?;
            let mut items = Items::with_capacity(py_seq.len());
            let filter = AnyFilter::new();
            let len = value.len().ok();

            for (index, element) in py_seq.iter().enumerate() {
                if let Some(next_include_exclude) = filter.index_filter(index, state, len)? {
                    let state = &mut state.scoped_include_exclude(next_include_exclude);
                    items.push(infer_to_python(&element, state)?);
                }
            }
            items
        }};
    }

    let value = match state.extra.mode {
        SerMode::Json => match ob_type {
            // `bool` and `None` can't be subclasses, `ObType::Int`, `ObType::Float`, `ObType::Str` refer to exact types
            ObType::None | ObType::Bool | ObType::Int | ObType::Str => value.clone().unbind(),
            // have to do this to make sure subclasses of for example str are upcast to `str`
            ObType::IntSubclass => {
                if let Ok(i) = value.extract::<Int>() {
                    i.into_py_any(py)?
                } else {
                    return py_err!(PyTypeError; "Expected int, got {}", safe_repr(value));
                }
            }
            ObType::Float | ObType::FloatSubclass => {
                let v = value.extract::<f64>()?;
                if (v.is_nan() || v.is_infinite()) && state.config.inf_nan_mode == InfNanMode::Null {
                    return Ok(py.None());
                }
                v.into_py_any(py)?
            }
            ObType::Decimal | ObType::Fraction => value.to_string().into_py_any(py)?,
            ObType::StrSubclass => PyString::new(py, value.cast::<PyString>()?.to_str()?).into(),
            ObType::Bytes => state
                .config
                .bytes_mode
                .bytes_to_string(py, value.cast::<PyBytes>()?.as_bytes())?
                .into_py_any(py)?,
            ObType::Bytearray => {
                let py_byte_array = value.cast::<PyByteArray>()?;
                with_critical_section(py_byte_array, || {
                    // SAFETY: `py_byte_array` is protected by a critical section,
                    // which guarantees no mutation, and `bytes_to_string` does not
                    // run any code which could cause the critical section to be
                    // released.
                    let bytes = unsafe { py_byte_array.as_bytes() };
                    state.config.bytes_mode.bytes_to_string(py, bytes)?.into_py_any(py)
                })?
            }
            ObType::Tuple => {
                let elements = serialize_seq_filter!(PyTuple);
                PyList::new(py, elements)?.into()
            }
            ObType::List => {
                let elements = serialize_seq_filter!(PyList);
                PyList::new(py, elements)?.into()
            }
            ObType::Set => {
                let elements = serialize_seq!(PySet);
                PyList::new(py, elements)?.into()
            }
            ObType::Frozenset => {
                let elements = serialize_seq!(PyFrozenSet);
                PyList::new(py, elements)?.into()
            }
            ObType::Dict => {
                let dict = value.cast::<PyDict>()?;
                if unfiltered(state) {
                    let any_ser = AnySerializer::get();
                    transform_dict(
                        dict,
                        state,
                        |key, state| Ok(any_ser.json_key_py_no_infer(key, state)?.into_any()),
                        |value, state| infer_to_python(value, state),
                    )?
                    .into_any()
                    .unbind()
                } else {
                    serialize_pairs(dict.iter().map(Ok), state, serialize_to_python(py))?
                }
            }
            ObType::Datetime => {
                let datetime = state.config.temporal_mode.datetime_to_json(value.py(), value.cast()?)?;
                datetime.into_py_any(py)?
            }
            ObType::Date => {
                let date = state.config.temporal_mode.date_to_json(value.py(), value.cast()?)?;
                date.into_py_any(py)?
            }
            ObType::Time => {
                let time = state.config.temporal_mode.time_to_json(value.py(), value.cast()?)?;
                time.into_py_any(py)?
            }
            ObType::Timedelta => {
                let either_delta = EitherTimedelta::try_from(value)?;
                state.config.temporal_mode.timedelta_to_json(value.py(), either_delta)?
            }
            ObType::Url
            | ObType::MultiHostUrl
            | ObType::Path
            | ObType::Ipv4Address
            | ObType::Ipv6Address
            | ObType::Ipv4Network
            | ObType::Ipv6Network => serialize_via_str(value, serialize_to_python(py))?,
            ObType::Uuid => {
                let uuid = super::type_serializers::uuid::uuid_to_string(value)?;
                uuid.into_py_any(py)?
            }
            ObType::PydanticSerializable => serialize_pydantic_serializable(value, state, serialize_to_python(py))?,
            ObType::Dataclass => infer_serialize_dataclass(value, state, serialize_to_python(py))?,
            ObType::Enum => {
                let v = value.getattr(intern!(py, "value"))?;
                infer_to_python(&v, state)?
            }
            ObType::Generator => {
                // (gets iterated)
                state.user_code_ahead()?;
                let py_seq = value.cast::<PyIterator>()?;
                let mut items = Vec::new();
                let filter = AnyFilter::new();

                for (index, r) in py_seq.try_iter()?.enumerate() {
                    let element = r?;
                    if let Some(next_include_exclude) = filter.index_filter(index, state, None)? {
                        let state = &mut state.scoped_include_exclude(next_include_exclude);
                        items.push(infer_to_python(&element, state)?);
                    }
                }
                PyList::new(py, items)?.into()
            }
            ObType::Complex => {
                let v = value.cast::<PyComplex>()?;
                let complex_str = type_serializers::complex::complex_to_str(v);
                complex_str.into_py_any(py)?
            }
            ObType::Pattern => serialize_pattern(value, serialize_to_python(py))?,
            ObType::Unknown => {
                // (`fallback` or `str()` gets called)
                state.user_code_ahead()?;
                if let Some(fallback) = &state.extra.fallback {
                    let next_value = fallback.call1((value,))?;
                    let next_result = infer_to_python(&next_value, state);
                    return next_result;
                } else if state.extra.serialize_unknown {
                    serialize_unknown(value).into_py_any(py)?
                } else {
                    return Err(unknown_type_error(value));
                }
            }
        },
        _ => match ob_type {
            ObType::Tuple => {
                let elements = serialize_seq_filter!(PyTuple);
                PyTuple::new(py, elements)?.into()
            }
            ObType::List => {
                let elements = serialize_seq_filter!(PyList);
                PyList::new(py, elements)?.into()
            }
            ObType::Set => {
                let elements = serialize_seq!(PySet);
                PySet::new(py, &elements)?.into()
            }
            ObType::Frozenset => {
                let elements = serialize_seq!(PyFrozenSet);
                PyFrozenSet::new(py, &elements)?.into()
            }
            ObType::Dict => {
                let dict = value.cast::<PyDict>()?;
                if unfiltered(state) {
                    transform_dict(
                        dict,
                        state,
                        |key, state| Ok(infer_to_python(key, state)?.into_bound(py)),
                        |value, state| infer_to_python(value, state),
                    )?
                    .into_any()
                    .unbind()
                } else {
                    serialize_pairs(dict.iter().map(Ok), state, serialize_to_python(py))?
                }
            }
            ObType::PydanticSerializable => serialize_pydantic_serializable(value, state, serialize_to_python(py))?,
            ObType::Dataclass => infer_serialize_dataclass(value, state, serialize_to_python(py))?,
            ObType::Generator => {
                // (gets iterated, later)
                state.user_code_ahead()?;
                let iter = super::type_serializers::generator::SerializationIterator::new(
                    value.cast()?,
                    super::type_serializers::any::AnySerializer::get(),
                    SchemaFilter::default(),
                    state,
                );
                iter.into_py_any(py)?
            }
            ObType::Complex => {
                let v = value.cast::<PyComplex>()?;
                v.into_py_any(py)?
            }
            ObType::Fraction => value.to_string().into_py_any(py)?,
            ObType::Unknown => {
                // (`fallback` or `str()` gets called)
                state.user_code_ahead()?;
                if let Some(fallback) = &state.extra.fallback {
                    let next_value = fallback.call1((value,))?;
                    let next_result = infer_to_python(&next_value, state);
                    return next_result;
                }
                value.clone().unbind()
            }
            _ => value.clone().unbind(),
        },
    };
    Ok(value)
}

pub(crate) struct SerializeInfer<'slf, 'py> {
    value: &'slf Bound<'py, PyAny>,
    state: RefCell<&'slf mut SerializationState<'py>>,
}

impl<'slf, 'py> SerializeInfer<'slf, 'py> {
    pub(crate) fn new(value: &'slf Bound<'py, PyAny>, state: &'slf mut SerializationState<'py>) -> Self {
        Self {
            value,
            state: RefCell::new(state),
        }
    }
}

impl Serialize for SerializeInfer<'_, '_> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let state = &mut self.state.borrow_mut();
        infer_serialize(self.value, serializer, state)
    }
}

pub(crate) fn infer_serialize<'py, S: Serializer>(
    value: &Bound<'py, PyAny>,
    serializer: S,
    state: &mut SerializationState<'py>,
) -> Result<S::Ok, S::Error> {
    // Direct instances of the JSON-native types are told apart by their type pointer alone and written right here,
    // to the same effect as the general handling by `ObType` below (which is what anything else gets); see also
    // `infer_to_python()`.
    let lookup = state.extra.ob_type_lookup;
    match lookup.native_type(value) {
        NativeType::Str => {
            if guard_scalar(state) {
                return infer_serialize_known(lookup.get_type(value), value, serializer, state);
            }
            // SAFETY: the value is an exact `str`
            let py_str = unsafe { value.cast_unchecked::<PyString>() };
            return serialize_to_json(serializer)
                .serialize_str(py_str)
                .map_err(unwrap_ser_error);
        }
        NativeType::Int => {
            if guard_scalar(state) {
                return infer_serialize_known(lookup.get_type(value), value, serializer, state);
            }
            return match value.extract::<Int>() {
                Ok(v) => v.serialize(serializer),
                Err(e) => Err(py_err_se_err(e)),
            };
        }
        NativeType::Bool => {
            if guard_scalar(state) {
                return infer_serialize_known(lookup.get_type(value), value, serializer, state);
            }
            return serializer.serialize_bool(value.as_ptr() == unsafe { pyo3::ffi::Py_True() });
        }
        NativeType::None => {
            if guard_scalar(state) {
                return infer_serialize_known(lookup.get_type(value), value, serializer, state);
            }
            return serializer.serialize_none();
        }
        NativeType::Float => {
            if guard_scalar(state) {
                return infer_serialize_known(lookup.get_type(value), value, serializer, state);
            }
            // SAFETY: the value is an exact `float`
            let v = unsafe { pyo3::ffi::PyFloat_AS_DOUBLE(value.as_ptr()) };
            return type_serializers::float::serialize_f64(v, serializer, state.config.inf_nan_mode);
        }
        NativeType::List => {
            if unfiltered(state) {
                // SAFETY: the value is an exact `list`
                return infer_serialize_native_list(unsafe { value.cast_unchecked::<PyList>() }, serializer, state);
            }
        }
        NativeType::Dict => {
            if unfiltered(state) {
                // SAFETY: the value is an exact `dict`
                return infer_serialize_native_dict(unsafe { value.cast_unchecked::<PyDict>() }, serializer, state);
            }
        }
        NativeType::Other => {}
    }
    infer_serialize_known(lookup.get_type(value), value, serializer, state)
}

/// Whether a scalar / leaf (a value that isn't looked into, so can't be part of a reference cycle) has to go
/// through the recursion guard like everything else does, rather than skipping it as having no effect: only at the
/// depth limit (where guarding it fails), or once guarding anything has failed before on this state (the ids of the
/// values found too deep stay registered and count as recursive from then on: see `RecursionState::ever_failed`).
#[inline]
fn guard_scalar(state: &SerializationState<'_>) -> bool {
    state.rec_guard.at_depth_limit() || state.rec_guard.ever_failed()
}

/// `infer_serialize()` of an exact `list` with no include / exclude filtering: what `infer_serialize_known` does
/// for `ObType::List` then.
fn infer_serialize_native_list<'py, S: Serializer>(
    list: &Bound<'py, PyList>,
    serializer: S,
    state: &mut SerializationState<'py>,
) -> Result<S::Ok, S::Error> {
    let extra_serialize_unknown = state.extra.serialize_unknown;
    let mut guard = match state.recursion_guard(list.as_any(), INFER_DEF_REF_ID) {
        Ok(v) => v,
        Err(e) => {
            return if extra_serialize_unknown {
                serializer.serialize_str("...")
            } else {
                Err(py_err_se_err(e))
            };
        }
    };
    let state = guard.state();
    let mut seq = serializer.serialize_seq(Some(list.len()))?;
    for element in list.iter() {
        seq.serialize_element(&SerializeInfer::new(&element, state))?;
    }
    seq.end()
}

/// `infer_serialize()` of an exact `dict` with no include / exclude filtering: what `infer_serialize_known` does
/// for `ObType::Dict` then (`serialize_pairs`).
fn infer_serialize_native_dict<'py, S: Serializer>(
    dict: &Bound<'py, PyDict>,
    serializer: S,
    state: &mut SerializationState<'py>,
) -> Result<S::Ok, S::Error> {
    let extra_serialize_unknown = state.extra.serialize_unknown;
    let mut guard = match state.recursion_guard(dict.as_any(), INFER_DEF_REF_ID) {
        Ok(v) => v,
        Err(e) => {
            return if extra_serialize_unknown {
                serializer.serialize_str("...")
            } else {
                Err(py_err_se_err(e))
            };
        }
    };
    let state = guard.state();
    let mut map = serializer.serialize_map(None)?;
    for (key, value) in dict.iter() {
        // (`AnySerializer::json_key()`, whose outcome for an exact `str` is the string itself or the error
        // decoding it)
        if let Ok(py_str) = key.cast_exact::<PyString>() {
            let key = py_str.to_cow().map_err(py_err_se_err)?;
            map.serialize_entry(&key, &SerializeInfer::new(&value, state))?;
        } else {
            let key = infer_json_key(&key, state).map_err(py_err_se_err)?;
            map.serialize_entry(&key, &SerializeInfer::new(&value, state))?;
        }
    }
    map.end()
}

pub(crate) fn infer_serialize_known<'py, S: Serializer>(
    ob_type: ObType,
    value: &Bound<'py, PyAny>,
    serializer: S,
    state: &mut SerializationState<'py>,
) -> Result<S::Ok, S::Error> {
    let extra_serialize_unknown = state.extra.serialize_unknown;
    // Leaves written out from the value alone can't take part in a reference cycle (nothing else gets serialized
    // while they are), so going through the recursion guard changes nothing for them while `guard_scalar()` says
    // so: skipped then (otherwise they take it like anything else, for exactly its errors and bookkeeping).
    if matches!(
        ob_type,
        ObType::None
            | ObType::Bool
            | ObType::Int
            | ObType::IntSubclass
            | ObType::Float
            | ObType::FloatSubclass
            | ObType::Str
            | ObType::StrSubclass
            | ObType::Bytes
            | ObType::Bytearray
    ) && !guard_scalar(state)
    {
        return infer_serialize_leaf(ob_type, value, serializer, state);
    }
    let mut guard = match state.recursion_guard(value, INFER_DEF_REF_ID) {
        Ok(v) => v,
        Err(e) => {
            return if extra_serialize_unknown {
                serializer.serialize_str("...")
            } else {
                Err(py_err_se_err(e))
            };
        }
    };
    let state = guard.state();

    macro_rules! serialize_seq {
        ($t:ty) => {{
            let state = &mut state.scoped_include_exclude(IncludeExclude::empty());
            let py_seq = value.cast::<$t>().map_err(py_err_se_err)?;
            let mut seq = serializer.serialize_seq(Some(py_seq.len()))?;
            for element in py_seq.iter() {
                let item_serializer = SerializeInfer::new(&element, state);
                seq.serialize_element(&item_serializer)?
            }
            seq.end()
        }};
    }

    macro_rules! serialize_seq_filter {
        ($t:ty) => {{
            let py_seq = value.cast::<$t>().map_err(py_err_se_err)?;
            let mut seq = serializer.serialize_seq(Some(py_seq.len()))?;
            // (taken up front whether or not it gets looked at, as it always was: `__len__` can tell)
            let len = value.len().ok();
            if unfiltered(state) {
                // (what the filtering comes down to then)
                for element in py_seq.iter() {
                    let item_serializer = SerializeInfer::new(&element, state);
                    seq.serialize_element(&item_serializer)?
                }
            } else {
                let filter = AnyFilter::new();
                for (index, element) in py_seq.iter().enumerate() {
                    if let Some(next_include_exclude) = filter.index_filter(index, state, len).map_err(py_err_se_err)? {
                        let state = &mut state.scoped_include_exclude(next_include_exclude);
                        let item_serializer = SerializeInfer::new(&element, state);
                        seq.serialize_element(&item_serializer)?
                    }
                }
            }
            seq.end()
        }};
    }

    match ob_type {
        ObType::None
        | ObType::Bool
        | ObType::Int
        | ObType::IntSubclass
        | ObType::Float
        | ObType::FloatSubclass
        | ObType::Str
        | ObType::StrSubclass
        | ObType::Bytes
        | ObType::Bytearray => infer_serialize_leaf(ob_type, value, serializer, state),
        ObType::Complex => {
            let v = value.cast::<PyComplex>().map_err(py_err_se_err)?;
            let complex_str = type_serializers::complex::complex_to_str(v);
            Ok(serializer.collect_str::<String>(&complex_str)?)
        }
        ObType::Decimal | ObType::Fraction => value.to_string().serialize(serializer),
        ObType::Dict => {
            let dict = value.cast::<PyDict>().map_err(py_err_se_err)?;
            serialize_pairs(dict.iter().map(Ok), state, serialize_to_json(serializer)).map_err(unwrap_ser_error)
        }
        ObType::List => serialize_seq_filter!(PyList),
        ObType::Tuple => serialize_seq_filter!(PyTuple),
        ObType::Set => serialize_seq!(PySet),
        ObType::Frozenset => serialize_seq!(PyFrozenSet),
        ObType::Datetime => {
            let py_datetime = value.cast().map_err(py_err_se_err)?;
            state.config.temporal_mode.datetime_serialize(py_datetime, serializer)
        }
        ObType::Date => {
            let py_date = value.cast().map_err(py_err_se_err)?;
            state.config.temporal_mode.date_serialize(py_date, serializer)
        }
        ObType::Time => {
            let py_time = value.cast().map_err(py_err_se_err)?;
            state.config.temporal_mode.time_serialize(py_time, serializer)
        }
        ObType::Timedelta => {
            let either_delta = EitherTimedelta::try_from(value).map_err(py_err_se_err)?;
            state.config.temporal_mode.timedelta_serialize(either_delta, serializer)
        }
        ObType::Url
        | ObType::MultiHostUrl
        | ObType::Path
        | ObType::Ipv4Address
        | ObType::Ipv6Address
        | ObType::Ipv4Network
        | ObType::Ipv6Network => serialize_via_str(value, serialize_to_json(serializer)).map_err(unwrap_ser_error),
        ObType::PydanticSerializable => {
            serialize_pydantic_serializable(value, state, serialize_to_json(serializer)).map_err(unwrap_ser_error)
        }
        ObType::Dataclass => {
            infer_serialize_dataclass(value, state, serialize_to_json(serializer)).map_err(unwrap_ser_error)
        }
        ObType::Uuid => {
            let uuid = super::type_serializers::uuid::uuid_to_string(value).map_err(py_err_se_err)?;
            serializer.serialize_str(&uuid)
        }
        ObType::Enum => {
            let v = value.getattr(intern!(value.py(), "value")).map_err(py_err_se_err)?;
            infer_serialize(&v, serializer, state)
        }
        ObType::Generator => {
            // (gets iterated)
            state.user_code_ahead().map_err(py_err_se_err)?;
            let py_seq = value.cast::<PyIterator>().map_err(py_err_se_err)?;
            let mut seq = serializer.serialize_seq(None)?;
            let filter = AnyFilter::new();
            for (index, r) in py_seq.try_iter().map_err(py_err_se_err)?.enumerate() {
                let element = r.map_err(py_err_se_err)?;
                let op_next = filter.index_filter(index, state, None).map_err(py_err_se_err)?;
                if let Some(next_include_exclude) = op_next {
                    let state = &mut state.scoped_include_exclude(next_include_exclude);
                    let item_serializer = SerializeInfer::new(&element, state);
                    seq.serialize_element(&item_serializer)?;
                }
            }
            seq.end()
        }
        ObType::Pattern => serialize_pattern(value, serialize_to_json(serializer)).map_err(unwrap_ser_error),
        ObType::Unknown => {
            // (`fallback` or `str()` gets called)
            state.user_code_ahead().map_err(py_err_se_err)?;
            if let Some(fallback) = &state.extra.fallback {
                let next_value = fallback.call1((value,)).map_err(py_err_se_err)?;
                infer_serialize(&next_value, serializer, state)
            } else if state.extra.serialize_unknown {
                serializer.serialize_str(&serialize_unknown(value))
            } else {
                let msg = format!(
                    "{}Unable to serialize unknown type: {}",
                    SERIALIZATION_ERR_MARKER,
                    safe_repr(&value.get_type()),
                );
                Err(S::Error::custom(msg))
            }
        }
    }
}

/// The `infer_serialize_known()` of the leaf types that are written out from the value alone.
#[inline]
fn infer_serialize_leaf<'py, S: Serializer>(
    ob_type: ObType,
    value: &Bound<'py, PyAny>,
    serializer: S,
    state: &mut SerializationState<'py>,
) -> Result<S::Ok, S::Error> {
    macro_rules! serialize {
        ($t:ty) => {
            match value.extract::<$t>() {
                Ok(v) => v.serialize(serializer),
                Err(e) => Err(py_err_se_err(e)),
            }
        };
    }
    match ob_type {
        ObType::None => serializer.serialize_none(),
        ObType::Int | ObType::IntSubclass => serialize!(Int),
        ObType::Bool => serialize!(bool),
        ObType::Float | ObType::FloatSubclass => {
            let v = value.extract::<f64>().map_err(py_err_se_err)?;
            type_serializers::float::serialize_f64(v, serializer, state.config.inf_nan_mode)
        }
        ObType::Str | ObType::StrSubclass => {
            let py_str = value.cast::<PyString>().map_err(py_err_se_err)?;
            serialize_to_json(serializer)
                .serialize_str(py_str)
                .map_err(unwrap_ser_error)
        }
        ObType::Bytes => {
            let py_bytes = value.cast::<PyBytes>().map_err(py_err_se_err)?;
            state.config.bytes_mode.serialize_bytes(py_bytes.as_bytes(), serializer)
        }
        ObType::Bytearray => {
            let py_byte_array = value.cast::<PyByteArray>().map_err(py_err_se_err)?;
            with_critical_section(py_byte_array, || {
                // SAFETY: `py_byte_array` is protected by a critical section,
                // which guarantees no mutation, and `serialize_bytes` does not
                // run any code which could cause the critical section to be
                // released.
                let bytes = unsafe { py_byte_array.as_bytes() };
                state.config.bytes_mode.serialize_bytes(bytes, serializer)
            })
        }
        _ => unreachable!("not a leaf type: {ob_type:?}"),
    }
}

fn unknown_type_error(value: &Bound<'_, PyAny>) -> PyErr {
    PydanticSerializationError::new_err(format!(
        "Unable to serialize unknown type: {}",
        safe_repr(&value.get_type())
    ))
}

fn serialize_unknown<'py>(value: &Bound<'py, PyAny>) -> Cow<'py, str> {
    if let Ok(s) = value.str() {
        s.to_string_lossy().into_owned().into()
    } else if let Ok(name) = value.get_type().qualname() {
        format!("<Unserializable {name} object>").into()
    } else {
        "<Unserializable object>".into()
    }
}

pub(crate) fn infer_json_key<'a, 'py>(
    key: &'a Bound<'py, PyAny>,
    state: &mut SerializationState<'py>,
) -> PyResult<Cow<'a, str>> {
    let ob_type = state.extra.ob_type_lookup.get_type(key);
    infer_json_key_known(ob_type, key, state)
}

pub(crate) fn infer_json_key_known<'a, 'py>(
    ob_type: ObType,
    key: &'a Bound<'py, PyAny>,
    state: &mut SerializationState<'py>,
) -> PyResult<Cow<'a, str>> {
    match ob_type {
        ObType::None => super::type_serializers::simple::none_json_key(),
        ObType::Int | ObType::IntSubclass => super::type_serializers::simple::to_str_json_key(key),
        ObType::Float | ObType::FloatSubclass => {
            let v = key.extract::<f64>()?;
            if (v.is_nan() || v.is_infinite()) && state.config.inf_nan_mode == InfNanMode::Null {
                super::type_serializers::simple::none_json_key()
            } else {
                super::type_serializers::simple::to_str_json_key(key)
            }
        }
        ObType::Decimal | ObType::Fraction => Ok(Cow::Owned(key.to_string())),
        ObType::Bool => super::type_serializers::simple::bool_json_key(key),
        ObType::Str | ObType::StrSubclass => {
            let py_str = key.cast::<PyString>()?;
            match ascii_str_data(py_str) {
                Some(s) => Ok(Cow::Borrowed(s)),
                None => py_str.to_cow(),
            }
        }
        ObType::Bytes => state
            .config
            .bytes_mode
            .bytes_to_string(key.py(), key.cast::<PyBytes>()?.as_bytes()),
        ObType::Bytearray => {
            let py_byte_array = key.cast::<PyByteArray>()?;
            with_critical_section(py_byte_array, || {
                // SAFETY: `py_byte_array` is protected by a critical section,
                // which guarantees no mutation, and `bytes_to_string` does not
                // run any code which could cause the critical section to be
                // released.
                let bytes = unsafe { py_byte_array.as_bytes() };
                state.config.bytes_mode.bytes_to_string(key.py(), bytes)
            })
            .map(|cow| Cow::Owned(cow.into_owned()))
        }
        ObType::Datetime => state.config.temporal_mode.datetime_json_key(key.cast()?),
        ObType::Date => state.config.temporal_mode.date_json_key(key.cast()?),
        ObType::Time => state.config.temporal_mode.time_json_key(key.cast()?),
        ObType::Uuid => {
            let uuid = super::type_serializers::uuid::uuid_to_string(key)?;
            Ok(Cow::Owned(uuid))
        }
        ObType::Timedelta => {
            let either_delta = EitherTimedelta::try_from(key)?;
            state.config.temporal_mode.timedelta_json_key(&either_delta)
        }
        ObType::Url
        | ObType::MultiHostUrl
        | ObType::Path
        | ObType::Ipv4Address
        | ObType::Ipv6Address
        | ObType::Ipv4Network
        | ObType::Ipv6Network => {
            // FIXME it would be nice to have a "PyCow" which carries ownership of the Python type too
            Ok(Cow::Owned(key.str()?.to_string_lossy().into_owned()))
        }
        ObType::Tuple => {
            let mut key_build = super::type_serializers::tuple::KeyBuilder::new();
            for element in key.cast::<PyTuple>()?.iter_borrowed() {
                key_build.push(&infer_json_key(&element, state)?);
            }
            Ok(Cow::Owned(key_build.finish()))
        }
        ObType::List | ObType::Set | ObType::Frozenset | ObType::Dict | ObType::Generator => {
            py_err!(PyTypeError; "`{ob_type}` not valid as object key")
        }
        ObType::Dataclass | ObType::PydanticSerializable => {
            // check that the instance is hashable
            key.hash()?;
            let key = key.str()?.to_string();
            Ok(Cow::Owned(key))
        }
        ObType::Enum => {
            let k = key.getattr(intern!(key.py(), "value"))?;
            infer_json_key(&k, state).map(|cow| Cow::Owned(cow.into_owned()))
        }
        ObType::Complex => {
            let v = key.cast::<PyComplex>()?;
            Ok(type_serializers::complex::complex_to_str(v).into())
        }
        ObType::Pattern => Ok(Cow::Owned(
            key.getattr(intern!(key.py(), "pattern"))?
                .str()?
                .to_string_lossy()
                .into_owned(),
        )),
        ObType::Unknown => {
            // (`fallback` or `str()` gets called)
            state.user_code_ahead()?;
            if let Some(fallback) = &state.extra.fallback {
                let next_key = fallback.call1((key,))?;
                infer_json_key(&next_key, state).map(|cow| Cow::Owned(cow.into_owned()))
            } else if state.extra.serialize_unknown {
                Ok(serialize_unknown(key))
            } else {
                Err(unknown_type_error(key))
            }
        }
    }
}

/// `value.__pydantic_serializer__` (normally the class attribute of a model or Pydantic dataclass instance).
fn pydantic_serializer_attribute<'py>(value: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    let py = value.py();
    #[cfg(all(Py_3_11, not(any(PyPy, GraalPy, Py_LIMITED_API, Py_GIL_DISABLED))))]
    // SAFETY: a valid object and an interned name, GIL held; a new reference or null with an exception set.
    unsafe {
        Bound::from_owned_ptr_or_err(
            py,
            SERIALIZABLE_TYPES.get_class_attribute(py, value.as_ptr(), intern!(py, "__pydantic_serializer__").as_ptr()),
        )
    }
    #[cfg(not(all(Py_3_11, not(any(PyPy, GraalPy, Py_LIMITED_API, Py_GIL_DISABLED)))))]
    value.getattr(intern!(py, "__pydantic_serializer__"))
}

/// `value.__pydantic_serializer__` as (exactly) a `SchemaSerializer`.
pub(crate) fn get_pydantic_serializer<'py>(value: &Bound<'py, PyAny>) -> PyResult<Bound<'py, SchemaSerializer>> {
    pydantic_serializer_attribute(value)?
        .cast_into_exact()
        .map_err(Into::into)
}

/// `hasattr(value, '__pydantic_serializer__')` (errors other than an `AttributeError` swallowed as well).
pub(crate) fn has_pydantic_serializer(value: &Bound<'_, PyAny>) -> bool {
    let py = value.py();
    #[cfg(all(Py_3_11, not(any(PyPy, GraalPy, Py_LIMITED_API, Py_GIL_DISABLED))))]
    // SAFETY: as above.
    unsafe {
        match SERIALIZABLE_TYPES.get_optional_class_attribute(
            py,
            value.as_ptr(),
            intern!(py, "__pydantic_serializer__").as_ptr(),
        ) {
            Ok(found) if !found.is_null() => {
                pyo3::ffi::Py_DECREF(found);
                true
            }
            Ok(_) => false,
            Err(()) => {
                // (`hasattr()` semantics as used here: any error means no)
                pyo3::ffi::PyErr_Clear();
                false
            }
        }
    }
    #[cfg(not(all(Py_3_11, not(any(PyPy, GraalPy, Py_LIMITED_API, Py_GIL_DISABLED)))))]
    value.hasattr(intern!(py, "__pydantic_serializer__")).unwrap_or(false)
}

/// How the instances of the classes seen by `get_pydantic_serializer()`/`has_pydantic_serializer()` (values
/// serialized by inference: `Any` fields, containers of `Any`, duck typing) can be accessed, see `model_instance`.
#[cfg(all(Py_3_11, not(any(PyPy, GraalPy, Py_LIMITED_API, Py_GIL_DISABLED))))]
static SERIALIZABLE_TYPES: crate::model_instance::TypeCache<64> = crate::model_instance::TypeCache::new();

/// Serialize `value` as if it had a `__pydantic_serializer__` attribute
///
/// `do_serialize` should be a closure which performs serialization without type inference
fn serialize_pydantic_serializable<'py, S: DoSerialize>(
    value: &Bound<'py, PyAny>,
    state: &mut SerializationState<'py>,
    do_serialize: S,
) -> Result<S::Ok, S::Error> {
    // (`cast()`, not `cast_exact()`, hence not `get_pydantic_serializer()`)
    let py_serializer = pydantic_serializer_attribute(value)?;
    call_pydantic_serializer(py_serializer.cast().map_err(Into::into)?, value, state, do_serialize)
}

pub(crate) fn call_pydantic_serializer<'py, S: DoSerialize>(
    serializer: &Bound<'py, SchemaSerializer>,
    value: &Bound<'py, PyAny>,
    state: &mut SerializationState<'py>,
    do_serialize: S,
) -> Result<S::Ok, S::Error> {
    let state = &mut state.scoped_set(|s| &mut s.config, serializer.get().config);

    // Avoid falling immediately back into inference because we need to use the serializer
    // to drive the next step of serialization
    do_serialize.serialize_no_infer(&serializer.get().serializer, value, state)
}

fn serialize_pattern<S: DoSerialize>(value: &Bound<'_, PyAny>, do_serialize: S) -> Result<S::Ok, S::Error> {
    let pattern = value.getattr(intern!(value.py(), "pattern"))?;
    serialize_via_str(&pattern, do_serialize)
}

/// Serializes `value` as a dataclass where all fields are serialized using type inference.
fn infer_serialize_dataclass<'py, S: DoSerialize>(
    value: &Bound<'py, PyAny>,
    state: &mut SerializationState<'py>,
    do_serialize: S,
) -> Result<S::Ok, S::Error> {
    let py = value.py();
    let fields = value
        .getattr(intern!(py, "__dataclass_fields__"))?
        .cast_into::<PyDict>()
        .map_err(PyErr::from)?;
    let field_type_marker = get_field_marker(py)?;

    let next = move |(field_name, field): (Bound<'py, PyAny>, Bound<'py, PyAny>)| -> PyResult<Option<(Bound<'py, PyAny>, Bound<'py, PyAny>)>> {
        let field_type = field.getattr(intern!(py, "_field_type"))?;
        if field_type.is(field_type_marker) {
            let value = value.getattr(field_name.cast::<PyString>()?)?;
            Ok(Some((field_name, value)))
        } else {
            Ok(None)
        }
    };

    let pairs_iter = fields.iter().filter_map(move |field| next(field).transpose());

    serialize_pairs(pairs_iter, state, do_serialize)
}

/// needed to match the logic from dataclasses.fields `tuple(f for f in fields.values() if f._field_type is _FIELD)`
fn get_field_marker(py: Python<'_>) -> PyResult<&Bound<'_, PyAny>> {
    static DC_FIELD_MARKER: PyOnceLock<Py<PyAny>> = PyOnceLock::new();

    DC_FIELD_MARKER.import(py, "dataclasses", "_FIELD")
}

fn serialize_pairs<'py, S: DoSerialize>(
    pairs_iter: impl Iterator<Item = PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>)>>,
    state: &mut SerializationState<'py>,
    do_serialize: S,
) -> Result<S::Ok, S::Error> {
    let mut map_serializer = do_serialize.serialize_map()?;
    let any_ser = AnySerializer::get();

    if unfiltered(state) {
        // (what the filtering comes down to then)
        for result in pairs_iter {
            let (key, value) = result?;
            map_serializer.serialize_entry(&key, any_ser, &value, any_ser, state)?;
        }
    } else {
        let filter = AnyFilter::new();
        for result in pairs_iter {
            let (key, value) = result?;
            if let Some(next_include_exclude) = filter.key_filter(&key, state)? {
                let state = &mut state.scoped_include_exclude(next_include_exclude);
                map_serializer.serialize_entry(&key, any_ser, &value, any_ser, state)?;
            }
        }
    }
    map_serializer.end()
}

/// Whether no include / exclude applies at this point (in which case none applies below it either)
#[inline]
pub(crate) fn unfiltered(state: &SerializationState<'_>) -> bool {
    state.include().is_none() && state.exclude().is_none()
}

/// The Python dict `{key_fn(k): value_fn(v) for k, v in dict.items()}` (in that order of evaluation, entries in
/// iteration order), for key and value functions that mostly hand back their argument itself - the typical
/// outcome for JSON-like data.
///
/// For an exact dict of three or more entries, nothing gets built as long as the entries come out as they are:
/// should all of them, the result is a plain copy of the dict (a single allocation, no hashing). At the first
/// value that comes out as another object a copy is made with that value swapped in, and so are further values
/// that come out as other objects. Smaller dicts are quicker built up from scratch whatever their values, and
/// should a key come out as another object, the rest of the dict is built up entry by entry in any case - what was
/// done so far being carried over as is - since replacing a key of a copy would move it to the end. The same goes
/// for a key that swapping the value in doesn't find in the copy (an object whose hash changed since it was put in
/// the dict, in breach of the protocol - the copy holds it under the old hash, setting it adds it a second time
/// under the new one): the entry can't be patched. (Copying or building up gives the same dict, the choice is only
/// about what is less work.)
pub(crate) fn transform_dict<'py>(
    dict: &Bound<'py, PyDict>,
    state: &mut SerializationState<'py>,
    mut key_fn: impl FnMut(&Bound<'py, PyAny>, &mut SerializationState<'py>) -> PyResult<Bound<'py, PyAny>>,
    mut value_fn: impl FnMut(&Bound<'py, PyAny>, &mut SerializationState<'py>) -> PyResult<Py<PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
    let py = dict.py();
    let mut iter = dict.iter();
    // (only an exact dict is sure to copy as its raw entries - which is what gets iterated - and quickly so)
    if dict.is_exact_instance_of::<PyDict>() && dict.len() >= 3 {
        // the leading entries known to come out as they are
        let mut done: usize = 0;
        // the output, once some value came out as another object: a copy of the dict with those swapped in, along
        // with its length (that of the dict when copied)
        let mut copied: Option<(Bound<'py, PyDict>, usize)> = None;
        loop {
            let Some((key, value)) = iter.next() else {
                return match copied {
                    Some((out, _)) => Ok(out),
                    None => dict.copy(),
                };
            };
            let new_key = key_fn(&key, state)?;
            // (as a `Bound`: one that turns out to be the original is dropped again right here)
            let new_value = value_fn(&value, state)?.into_bound(py);
            // whether the entry comes out as it is or could be patched in the copy: the key is the same object, and
            // the value too or setting it did replace the value of the entry (didn't add one)
            let patched = new_key.is(&key)
                && (new_value.is(&value) || {
                    let (out, len) = match &copied {
                        Some(copied) => copied,
                        None => {
                            let out = dict.copy()?;
                            let len = out.len();
                            copied.insert((out, len))
                        }
                    };
                    out.set_item(&key, &new_value)?;
                    out.len() == *len
                });
            if !patched {
                // switch to building the dict up: the entries dealt with so far, then this one, then the rest
                let built = match &copied {
                    Some((out, _)) => leading_entries(out, done)?,
                    None => leading_entries(dict, done)?,
                };
                built.set_item(new_key, new_value)?;
                return transform_rest(built, iter, state, key_fn, value_fn);
            }
            done += 1;
        }
    }
    transform_rest(PyDict::new(py), iter, state, key_fn, value_fn)
}

/// A new dict of the first `n` entries of `dict`.
fn leading_entries<'py>(dict: &Bound<'py, PyDict>, n: usize) -> PyResult<Bound<'py, PyDict>> {
    let built = PyDict::new(dict.py());
    for (key, value) in dict.iter().take(n) {
        built.set_item(key, value)?;
    }
    Ok(built)
}

/// `built` with the (transformed) entries `iter` still yields inserted.
fn transform_rest<'py>(
    built: Bound<'py, PyDict>,
    iter: pyo3::types::iter::BoundDictIterator<'py>,
    state: &mut SerializationState<'py>,
    mut key_fn: impl FnMut(&Bound<'py, PyAny>, &mut SerializationState<'py>) -> PyResult<Bound<'py, PyAny>>,
    mut value_fn: impl FnMut(&Bound<'py, PyAny>, &mut SerializationState<'py>) -> PyResult<Py<PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
    for (key, value) in iter {
        let new_key = key_fn(&key, state)?;
        let new_value = value_fn(&value, state)?;
        built.set_item(new_key, new_value)?;
    }
    Ok(built)
}
