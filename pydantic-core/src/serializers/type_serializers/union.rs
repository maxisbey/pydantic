use pyo3::intern;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyTuple};
use smallvec::SmallVec;
use std::borrow::Cow;
use std::sync::Arc;
use std::sync::OnceLock;

use crate::build_tools::py_schema_err;
use crate::common::union::{Discriminator, SMALL_UNION_THRESHOLD};
use crate::definitions::DefinitionsBuilder;
use crate::serializers::PydanticSerializationUnexpectedValue;
use crate::serializers::SerializationState;
use crate::serializers::extra::IncludeExclude;
use crate::serializers::extra::JsonForm;
use crate::serializers::extra::ScopedSetState;
use crate::serializers::ser::{PythonSerializer, RawJson};
use crate::serializers::shared::HumanFormatter;
use crate::tools::PyHashTable;
use crate::tools::SchemaDict;

use super::{
    BuildSerializer, CombinedSerializer, SerCheck, TypeSerializer, infer_json_key, infer_serialize, infer_to_python,
};

#[derive(Debug)]
pub struct UnionSerializer {
    choices: UnionChoices,
    name: String,
}

impl BuildSerializer for UnionSerializer {
    const EXPECTED_TYPE: &'static str = "union";

    fn build(
        schema: &Bound<'_, PyDict>,
        config: Option<&Bound<'_, PyDict>>,
        definitions: &mut DefinitionsBuilder<Arc<CombinedSerializer>>,
    ) -> PyResult<Arc<CombinedSerializer>> {
        let py = schema.py();
        let choices = schema
            .get_as_req::<Bound<'_, PyList>>(intern!(py, "choices"))?
            .iter()
            .map(|choice| {
                let choice = match choice.cast::<PyTuple>() {
                    Ok(py_tuple) => py_tuple.get_item(0)?,
                    Err(_) => choice,
                };
                CombinedSerializer::build(choice.cast()?, config, definitions)
            })
            .collect::<PyResult<_>>()?;
        let choices = match UnionChoices::from_choices(choices)? {
            FromChoicesOutput::Single(s) => return Ok(s),
            FromChoicesOutput::Multiple(m) => m,
        };

        let descr = choices
            .choices
            .iter()
            .map(|v| v.get_name())
            .collect::<Vec<_>>()
            .join(", ");

        Ok(CombinedSerializer::Union(Self {
            choices,
            name: format!("Union[{descr}]"),
        })
        .into())
    }
}

impl_py_gc_traverse!(UnionSerializer { choices });

impl TypeSerializer for UnionSerializer {
    // (kept out of the `CombinedSerializer` dispatch, which stays a thin switch that way)
    #[inline(never)]
    fn to_python<'py>(&self, value: &Bound<'py, PyAny>, state: &mut SerializationState<'py>) -> PyResult<Py<PyAny>> {
        self.choices
            .serialize(
                value,
                |comb_serializer, state| comb_serializer.to_python(value, state),
                state,
            )?
            .map_or_else(|| infer_to_python(value, state), Ok)
    }
    fn json_key<'a, 'py>(
        &self,
        key: &'a Bound<'py, PyAny>,
        state: &mut SerializationState<'py>,
    ) -> PyResult<Cow<'a, str>> {
        self.choices
            .serialize(
                key,
                |comb_serializer, state| comb_serializer.json_key(key, state),
                state,
            )?
            .map_or_else(|| infer_json_key(key, state), Ok)
    }
    fn serde_serialize<'py, S: serde::ser::Serializer>(
        &self,
        value: &Bound<'py, PyAny>,
        serializer: S,
        state: &mut SerializationState<'py>,
    ) -> Result<S::Ok, S::Error> {
        let selected = self.choices.serialize(
            value,
            |comb_serializer, state| select_json(comb_serializer, value, state),
            state,
        );
        finish_json(selected, value, serializer, state)
    }

    fn get_name(&self) -> &str {
        &self.name
    }

    fn retry_with_lax_check(&self) -> bool {
        self.choices.retry_with_lax_check()
    }
}

#[derive(Debug)]
pub struct TaggedUnionSerializer {
    discriminator: Box<Discriminator>,
    lookup: PyHashTable<usize>,
    choices: UnionChoices,
    name: OnceLock<String>,
}

impl BuildSerializer for TaggedUnionSerializer {
    const EXPECTED_TYPE: &'static str = "tagged-union";

    fn build(
        schema: &Bound<'_, PyDict>,
        config: Option<&Bound<'_, PyDict>>,
        definitions: &mut DefinitionsBuilder<Arc<CombinedSerializer>>,
    ) -> PyResult<Arc<CombinedSerializer>> {
        let py = schema.py();
        let discriminator = Discriminator::new(&schema.get_as_req(intern!(py, "discriminator"))?)?;

        let choices_map: Bound<PyDict> = schema.get_as_req(intern!(py, "choices"))?;
        let mut lookup = PyHashTable::with_capacity(choices_map.len());
        let mut choices = Vec::with_capacity(choices_map.len());

        for (idx, (choice_key, choice_schema)) in choices_map.into_iter().enumerate() {
            let serializer = CombinedSerializer::build(choice_schema.cast()?, config, definitions)?;
            choices.push(serializer);

            // Keys should be unique, because they came from a dict
            lookup.insert_unique(choice_key, idx)?;
        }

        let choices = match UnionChoices::from_choices(choices)? {
            FromChoicesOutput::Single(s) => {
                return Ok(s);
            }
            FromChoicesOutput::Multiple(m) => m,
        };

        Ok(CombinedSerializer::TaggedUnion(Self {
            discriminator: Box::new(discriminator),
            lookup,
            choices,
            name: OnceLock::new(),
        })
        .into())
    }
}

impl_py_gc_traverse!(TaggedUnionSerializer {
    discriminator,
    lookup,
    choices
});

impl TypeSerializer for TaggedUnionSerializer {
    // (kept out of the `CombinedSerializer` dispatch, which stays a thin switch that way)
    #[inline(never)]
    fn to_python<'py>(&self, value: &Bound<'py, PyAny>, state: &mut SerializationState<'py>) -> PyResult<Py<PyAny>> {
        if matches!(&*self.discriminator, Discriminator::Function(_)) {
            state.user_code_ahead()?;
        }
        self.tagged_union_serialize(
            value,
            |comb_serializer, state| comb_serializer.to_python(value, state),
            state,
        )?
        .map_or_else(|| infer_to_python(value, state), Ok)
    }
    fn json_key<'a, 'py>(
        &self,
        key: &'a Bound<'py, PyAny>,
        state: &mut SerializationState<'py>,
    ) -> PyResult<Cow<'a, str>> {
        self.tagged_union_serialize(
            key,
            |comb_serializer, state| comb_serializer.json_key(key, state),
            state,
        )?
        .map_or_else(|| infer_json_key(key, state), Ok)
    }
    fn serde_serialize<'py, S: serde::ser::Serializer>(
        &self,
        value: &Bound<'py, PyAny>,
        serializer: S,
        state: &mut SerializationState<'py>,
    ) -> Result<S::Ok, S::Error> {
        if matches!(&*self.discriminator, Discriminator::Function(_)) {
            state.user_code_ahead().map_err(super::py_err_se_err)?;
        }
        let selected = self.tagged_union_serialize(
            value,
            |comb_serializer, state| select_json(comb_serializer, value, state),
            state,
        );
        finish_json(selected, value, serializer, state)
    }

    fn get_name(&self) -> &str {
        self.name.get_or_init(|| {
            let mut descr = String::new();
            descr.push_str("TaggedUnion[");
            // TODO: there's probably a "joined" wrapper we could add to make this kind of pattern cleaner
            let mut first = true;
            for s in &self.choices.choices {
                if first {
                    first = false;
                } else {
                    descr.push_str(", ");
                }
                descr.push_str(s.get_name());
            }
            descr.push(']');
            descr
        })
    }

    fn retry_with_lax_check(&self) -> bool {
        self.choices.retry_with_lax_check()
    }
}

impl TaggedUnionSerializer {
    fn get_discriminator_value<'py>(&self, value: &Bound<'py, PyAny>) -> Option<Bound<'py, PyAny>> {
        let py = value.py();
        match &*self.discriminator {
            Discriminator::LookupPaths(lookup_paths) => {
                // FIXME: should we be emitting warnings for failed discriminator lookups?

                // we're pretty lax here, we allow either dict[key] or object.key, as we very well could
                // be doing a discriminator lookup on a typed dict, and there's no good way to check that
                // at this point. we could be more strict and only do this in lax mode...
                if let Ok(value_dict) = value.cast::<PyDict>() {
                    lookup_paths
                        .iter()
                        .find_map(|lookup_key| lookup_key.py_get_dict_item(value_dict).ok().flatten())
                } else {
                    lookup_paths
                        .iter()
                        .find_map(|lookup_key| lookup_key.simple_py_get_attr(value).ok().flatten())
                }
            }
            Discriminator::Function(func) => func.bind(py).call1((value,)).ok(),
        }
    }

    fn tagged_union_serialize<'py, S>(
        &self,
        value: &Bound<'py, PyAny>,
        // if this returns `Ok(v)`, we picked a union variant to serialize, where
        // `S` is intermediate state which can be passed on to the finalizer
        mut selector: impl FnMut(&CombinedSerializer, &mut SerializationState<'py>) -> PyResult<S>,
        state: &mut SerializationState<'py>,
    ) -> PyResult<Option<S>> {
        let choice = if let Some(tag) = self.get_discriminator_value(value)
            && let Some(&serializer_index) = self.lookup.get(&tag)?
        {
            &self.choices.choices[serializer_index]
        } else {
            // No tag found, fall back to left-to-right inference
            if in_top_level_union(state) {
                register_tagged_union_fallback_warning(value, state);
            }
            return self.choices.serialize(value, selector, state);
        };

        // Try a first pass with the appropriate checking level
        let err = match selector(choice, &mut scoped_check_level(state, initial_check_level(state))) {
            Ok(v) => return Ok(Some(v)),
            Err(err) => err,
        };

        // If not in a nested union, try lax check
        if in_top_level_union(state)
            && self.retry_with_lax_check()
            && let Ok(v) = selector(choice, &mut scoped_check_level(state, SerCheck::Lax))
        {
            return Ok(Some(v));
        }

        // The discriminator matched a specific variant but serialization failed.
        if in_top_level_union(state) {
            // Register a warning for the matched variant only, then
            // fall through to inference instead of trying all other variants.
            if let Ok(unexpected_value) = err.value(value.py()).cast::<PydanticSerializationUnexpectedValue>() {
                state.warnings.register_warning(unexpected_value.borrow().clone());
            } else {
                state
                    .warnings
                    .register_warning(PydanticSerializationUnexpectedValue::new_from_msg(Some(
                        err.to_string(),
                    )));
            }
            return Ok(None);
        }

        // In a nested union, propagate the error so the parent can retry
        Err(err)
    }
}

/// Whether currently in a top-level union serialization
fn in_top_level_union(state: &SerializationState<'_>) -> bool {
    state.check == SerCheck::None
}

/// Check level to use for the first pass of union serialization
/// - If we're in a nested union (state.check != None), we use the current check level
/// - If we're in a top-level union (state.check == None), we use strict checking
fn initial_check_level(state: &SerializationState<'_>) -> SerCheck {
    if in_top_level_union(state) {
        SerCheck::Strict
    } else {
        state.check
    }
}

#[derive(Debug)]
struct UnionChoices {
    choices: Vec<Arc<CombinedSerializer>>,
    /// Per choice: the address of the one class whose direct instances the choice accepts under strict
    /// checking - failing up front, before doing anything else, for any other value - or 0 if the choice
    /// is not of that kind (see `CombinedSerializer::strict_class_gate`).
    strict_gates: Vec<usize>,
}

impl_py_gc_traverse!(UnionChoices { choices });

enum FromChoicesOutput {
    Single(Arc<CombinedSerializer>),
    Multiple(UnionChoices),
}

/// The errors of the first pass over the choices: `(choice index, error)` in index order, nothing for the choices
/// that pass skipped (see `UnionChoices::serialize`).
type FirstPassErrors = SmallVec<[(usize, PyErr); SMALL_UNION_THRESHOLD]>;

impl UnionChoices {
    fn from_choices(choices: Vec<Arc<CombinedSerializer>>) -> PyResult<FromChoicesOutput> {
        match choices.len() {
            0 => py_schema_err!("One or more union choices required"),
            1 => Ok(FromChoicesOutput::Single(choices.into_iter().next().unwrap())),
            _ => {
                let strict_gates = choices
                    .iter()
                    .map(|choice| choice.strict_class_gate().map_or(0, |class| class.as_ptr() as usize))
                    .collect();
                Ok(FromChoicesOutput::Multiple(Self { choices, strict_gates }))
            }
        }
    }

    fn retry_with_lax_check(&self) -> bool {
        self.choices.iter().any(|c| c.retry_with_lax_check())
    }

    /// Try to serialize using the union choices from left to right
    fn serialize<'py, S>(
        &self,
        value: &Bound<'py, PyAny>,
        mut selector: impl FnMut(&CombinedSerializer, &mut SerializationState<'py>) -> PyResult<S>,
        state: &mut SerializationState<'py>,
    ) -> PyResult<Option<S>> {
        // try the serializers in left to right order with strict checking
        let mut errors = FirstPassErrors::new();

        // First try left-to-right with checks enabled, collecting errors
        // - at strict level if we're in a top-level union (state.check == None)
        // - otherwise, use the current check level
        let first_pass_check = initial_check_level(state);
        // Under strict checking, choices gated on the exact class of the value are known to fail for a
        // value of any other class without having done anything: those are skipped, and their errors only
        // produced (by running them after all) if it turns out that they are needed, i.e. that no choice
        // accepts the value. No gating if `serialize_as_any` is set (which turns every choice into
        // inference), or for `None` (which strict checking lets through to the fallback, i.e. inference).
        let gated_type = match first_pass_check == SerCheck::Strict && !state.extra.serialize_as_any && !value.is_none()
        {
            true => value.get_type().as_type_ptr() as usize,
            false => 0,
        };
        {
            let state = &mut scoped_check_level(state, first_pass_check);
            for (index, (comb_serializer, &gate)) in self.choices.iter().zip(&self.strict_gates).enumerate() {
                if gated_type != 0 && gate != 0 && gate != gated_type {
                    continue;
                }
                match selector(comb_serializer, state) {
                    Ok(v) => return Ok(Some(v)),
                    Err(err) => errors.push((index, err)),
                }
            }
        }

        // in a nested union, we immediately bail out with the collected errors
        if !in_top_level_union(state) {
            let errors = match self.complete_errors(errors, &mut selector, state, first_pass_check) {
                Ok(errors) => errors,
                Err(accepted) => return Ok(Some(accepted)),
            };
            return Err(union_serialization_unexpected_value(&errors));
        }

        // otherwise, in a top level union, we retry with lax checking if any choice supports it
        if self.retry_with_lax_check() {
            let state = &mut scoped_check_level(state, SerCheck::Lax);
            for comb_serializer in &self.choices {
                if let Ok(v) = selector(comb_serializer, state) {
                    return Ok(Some(v));
                }
            }
        }

        // ... and if that still didn't work, we register all collected errors as warnings
        let errors = match self.complete_errors(errors, &mut selector, state, first_pass_check) {
            Ok(errors) => errors,
            Err(accepted) => return Ok(Some(accepted)),
        };
        register_union_serialization_warnings(state, &errors);

        // ... before falling back to inference
        Ok(None)
    }

    /// The first-pass errors of all the choices, in order: the choices skipped by that pass are run now
    /// (at its check level) for theirs. Should one of those accept the value after all, that result is
    /// handed back as the `Err` instead.
    #[cold]
    fn complete_errors<'py, S>(
        &self,
        first_pass_errors: FirstPassErrors,
        selector: &mut impl FnMut(&CombinedSerializer, &mut SerializationState<'py>) -> PyResult<S>,
        state: &mut SerializationState<'py>,
        first_pass_check: SerCheck,
    ) -> Result<SmallVec<[PyErr; SMALL_UNION_THRESHOLD]>, S> {
        let state = &mut scoped_check_level(state, first_pass_check);
        let mut errors = SmallVec::with_capacity(self.choices.len());
        let mut first_pass_errors = first_pass_errors.into_iter().peekable();
        for (index, comb_serializer) in self.choices.iter().enumerate() {
            match first_pass_errors.next_if(|(error_index, _)| *error_index == index) {
                Some((_, err)) => errors.push(err),
                None => match selector(comb_serializer, state) {
                    Err(err) => errors.push(err),
                    Ok(accepted) => return Err(accepted),
                },
            }
        }
        Ok(errors)
    }
}

/// Set the serialization check level for the duration of the scoped state, helper just to reduce boilerplate
fn scoped_check_level<'scope, 'py>(
    state: &'scope mut SerializationState<'py>,
    check_level: SerCheck,
) -> ScopedSetState<'scope, 'py, impl for<'s> Fn(&'s mut SerializationState<'py>) -> &'s mut SerCheck, SerCheck> {
    state.scoped_set(|s| &mut s.check, check_level)
}

/// Produce an unexpected value error from errors encountered during union serialization
#[cold]
fn union_serialization_unexpected_value(errors: &[PyErr]) -> PyErr {
    // FIXME: used "joined" helper
    let message = errors.iter().map(ToString::to_string).collect::<Vec<_>>().join("\n");
    PydanticSerializationUnexpectedValue::new_from_msg(Some(message)).to_py_err()
}

/// Register warnings from errors encountered during union serialization
#[cold]
fn register_union_serialization_warnings(state: &mut SerializationState<'_>, errors: &[PyErr]) {
    let py = state.py();
    for err in errors {
        if let Ok(unexpected_value) = err.value(py).cast::<PydanticSerializationUnexpectedValue>() {
            state.warnings.register_warning(unexpected_value.borrow().clone());
        } else {
            state
                .warnings
                .register_warning(PydanticSerializationUnexpectedValue::new_from_msg(Some(
                    err.to_string(),
                )));
        }
    }
}

#[cold]
fn register_tagged_union_fallback_warning<'py>(value: &Bound<'py, PyAny>, state: &mut SerializationState<'py>) {
    state.warnings.register_warning(
        PydanticSerializationUnexpectedValue::new(
            Some("Defaulting to left to right union serialization - failed to get discriminator value for tagged union serialization".to_string()),
            None,
            None,
            Some(value.clone().unbind()),
        )
    );
}

/// What a union choice made of a value being written as JSON: the JSON itself (see `JsonTrial`), or the
/// JSON-mode Python object to write out by inference.
enum SelectedJson {
    Json(Vec<u8>),
    Python(Py<PyAny>),
}

/// The union selector for JSON output: in a first (strict) pass, a choice accepting direct instances of the value's
/// class only is put on trial (see `JsonTrial`) - unless indented output is being written, defaults get excluded
/// (compared against by `__eq__`) or an earlier trial of it had to be called off - and any choice not selected that
/// way is tried in Python mode as ever.
fn select_json<'py>(
    comb_serializer: &CombinedSerializer,
    value: &Bound<'py, PyAny>,
    state: &mut SerializationState<'py>,
) -> PyResult<SelectedJson> {
    if state.json_form != JsonForm::Off
        && state.check == SerCheck::Strict
        && !state.extra.exclude_defaults
        && !comb_serializer.json_trial_futile()
        && comb_serializer
            .strict_class_gate()
            .is_some_and(|class| value.get_type().is(class))
        && let Some(json) = json_trial(comb_serializer, value, state)
    {
        return Ok(SelectedJson::Json(json));
    }
    comb_serializer.to_python(value, state).map(SelectedJson::Python)
}

/// Writes `value` out as JSON by `comb_serializer` on the side: that JSON if it completes, `None` if it fails or
/// gets called off (in which case `comb_serializer` is not put on trial again) - with the state back to what it
/// was, either way.
fn json_trial<'py>(
    comb_serializer: &CombinedSerializer,
    value: &Bound<'py, PyAny>,
    state: &mut SerializationState<'py>,
) -> Option<Vec<u8>> {
    let mut buffer = std::mem::take(&mut state.json_trial.scratch);
    buffer.clear();
    // (rather than growing it in several steps from nothing, for the first trial of a call or a nested one)
    buffer.reserve(512);
    let warnings_before = state.warnings.len();
    let outer_called_off = state.json_trial.enter();
    let (completed, mut buffer) = match state.json_form {
        JsonForm::Compact => {
            let mut ser = PythonSerializer::new(buffer);
            let result = comb_serializer.serde_serialize(value, &mut ser, state);
            (result.is_ok(), ser.into_inner())
        }
        JsonForm::EscapeNonAscii => {
            // (the same formatter type -- and serializer instantiation -- as `to_json_bytes()` uses for that)
            let mut ser = PythonSerializer::with_formatter(buffer, HumanFormatter::new(None, true));
            let result = comb_serializer.serde_serialize(value, &mut ser, state);
            (result.is_ok(), ser.into_inner())
        }
        JsonForm::Off => unreachable!("no JSON trials unless writing compact JSON"),
    };
    let called_off = state.json_trial.leave(outer_called_off);
    if completed {
        Some(buffer)
    } else {
        state.warnings.truncate(warnings_before);
        if called_off {
            comb_serializer.set_json_trial_futile();
        }
        buffer.clear();
        state.json_trial.scratch = buffer;
        None
    }
}

/// Writes out what a union selected for a value being written as JSON (see `SelectedJson`; nothing: the value
/// itself, by inference).
fn finish_json<'py, S: serde::ser::Serializer>(
    selected: PyResult<Option<SelectedJson>>,
    value: &Bound<'py, PyAny>,
    serializer: S,
    state: &mut SerializationState<'py>,
) -> Result<S::Ok, S::Error> {
    match selected {
        Ok(Some(SelectedJson::Json(json))) => {
            debug_assert!(std::str::from_utf8(&json).is_ok());
            // SAFETY: JSON output is UTF-8 throughout: made of the UTF-8 forms of `str` objects (or what replaces
            // one that has none), UTF-8 checked bytes and ASCII (numbers, escapes, punctuation)
            let result =
                serde::Serialize::serialize(&RawJson(unsafe { std::str::from_utf8_unchecked(&json) }), serializer);
            // (the buffer is kept for the next trial)
            let mut json = json;
            json.clear();
            if json.capacity() > state.json_trial.scratch.capacity() {
                state.json_trial.scratch = json;
            }
            result
        }
        Ok(Some(SelectedJson::Python(v))) => {
            let state = &mut state.scoped_include_exclude(IncludeExclude::empty());
            infer_serialize(v.bind(value.py()), serializer, state)
        }
        Ok(None) => infer_serialize(value, serializer, state),
        Err(err) => Err(serde::ser::Error::custom(err.to_string())),
    }
}
