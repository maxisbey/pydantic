use std::fmt::{self, Write};
use std::str::FromStr;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, OnceLock};

use crate::py_gc::PyGcTraverse;
use ahash::AHashMap;
use jiter::JsonValue;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyString, PyTuple};
use pyo3::{PyTraverseError, PyVisit, intern};
use smallvec::SmallVec;

use crate::build_tools::py_schema_err;
use crate::build_tools::schema_or_config;
use crate::common::union::{Discriminator, SMALL_UNION_THRESHOLD};
use crate::errors::{ErrorType, ToErrorValue, ValError, ValLineError, ValResult};
use crate::input::{BorrowInput, Input, ValidatedDict};
use crate::lookup_key::dict_item_borrowed;
use crate::tools::SchemaDict;

use super::custom_error::CustomError;
use super::literal::{LiteralLookup, StringsLiteralInput};
use super::model::ModelValidator;
use super::model_fields::ModelFieldsValidator;
use super::{
    BuildValidator, CombinedValidator, DefinitionsBuilder, Exactness, ValidationState, Validator, build_validator,
};

#[derive(Debug)]
enum UnionMode {
    Smart,
    LeftToRight,
}

impl FromStr for UnionMode {
    type Err = PyErr;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "smart" => Ok(Self::Smart),
            "left_to_right" => Ok(Self::LeftToRight),
            s => py_schema_err!("Invalid union mode: `{s}`, expected `smart` or `left_to_right`"),
        }
    }
}

/// A member of the union.
#[derive(Debug)]
struct Choice {
    validator: Arc<CombinedValidator>,
    label: Option<String>,
    /// its `may_quick_reject()` (not to even ask the many that never do) -- valid once the union's `preselect` is
    /// (see `UnionValidator::preselect()`, which sets it; a plain byte to read in the validation loop)
    may_quick_reject: AtomicBool,
    /// for a model, its `max_fields_set()` -- per counting -- once known (see "dominated" in `validate_smart()`)
    max_fields_set: OnceLock<Option<usize>>,
    /// its `is_inert()`, once known (see `Deferred`)
    inert: OnceLock<bool>,
}

impl Choice {
    /// The (cached) `max_fields_set()` of the validator, for a model.
    fn max_fields_set(&self) -> Option<usize> {
        *(self.max_fields_set).get_or_init(|| self.validator.tag_model().and_then(ModelValidator::max_fields_set))
    }

    /// The label, or else the name of the validator (as used in error locations).
    fn name(&self) -> &str {
        self.label.as_deref().unwrap_or(self.validator.get_name())
    }

    /// The (cached) `is_inert()` of the validator.
    fn is_inert(&self) -> bool {
        *self
            .inert
            .get_or_init(|| self.validator.is_inert(&mut super::InertVisit::default()))
    }
}

pub struct UnionValidator {
    mode: UnionMode,
    choices: Vec<Choice>,
    // (boxed to keep the size of the validator down: for errors only)
    custom_error: Option<Box<CustomError>>,
    name: String,
    /// whether any member `may_quick_reject` or is a model (nothing to pre-select otherwise): derived from the
    /// members -- together with their `may_quick_reject` flags -- the first time this (or an enclosing union) needs
    /// it, a pure function of the schema, just not one to compute at build / import time for the many unions that
    /// never validate anything (see `preselect()`)
    preselect: OnceLock<bool>,
    /// see `TagIndex` (built at the first smart mode validation)
    tag_index: OnceLock<Option<Box<TagIndex>>>,
}

// (what `#[derive(Debug)]` produced for the original layout -- `choices` as `(validator, label)` pairs, `custom_error`
// inline -- leaving the derived pre-selection state out: the representation is that of the schema)
#[allow(clippy::missing_fields_in_debug)]
impl std::fmt::Debug for UnionValidator {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        struct Choices<'a>(&'a [Choice]);
        impl std::fmt::Debug for Choices<'_> {
            fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.debug_list()
                    .entries(self.0.iter().map(|choice| (&choice.validator, &choice.label)))
                    .finish()
            }
        }
        crate::tools::debug_struct(
            f,
            "UnionValidator",
            &[
                ("mode", &self.mode),
                ("choices", &Choices(&self.choices)),
                ("custom_error", &self.custom_error.as_deref()),
                ("name", &self.name),
            ],
        )
    }
}

impl BuildValidator for UnionValidator {
    const EXPECTED_TYPE: &'static str = "union";

    fn build(
        schema: &Bound<'_, PyDict>,
        config: Option<&Bound<'_, PyDict>>,
        definitions: &mut DefinitionsBuilder<Arc<CombinedValidator>>,
    ) -> PyResult<Arc<CombinedValidator>> {
        let py = schema.py();
        let choices: Vec<Choice> = schema
            .get_as_req::<Bound<'_, PyList>>(intern!(py, "choices"))?
            .iter()
            .map(|choice| {
                let mut label: Option<String> = None;
                let choice = match choice.cast::<PyTuple>() {
                    Ok(py_tuple) => {
                        let choice = py_tuple.get_item(0)?;
                        label = Some(py_tuple.get_item(1)?.to_string());
                        choice
                    }
                    Err(_) => choice,
                };
                let validator = build_validator(&choice, config, definitions)?;
                Ok(Choice {
                    validator,
                    label,
                    may_quick_reject: AtomicBool::new(false),
                    max_fields_set: OnceLock::new(),
                    inert: OnceLock::new(),
                })
            })
            .collect::<PyResult<_>>()?;

        let auto_collapse = || schema.get_as_req(intern!(py, "auto_collapse")).unwrap_or(true);
        let mode = schema
            .get_as::<Bound<'_, PyString>>(intern!(py, "mode"))?
            .map_or(Ok(UnionMode::Smart), |mode| mode.to_str().and_then(UnionMode::from_str))?;
        match choices.len() {
            0 => py_schema_err!("One or more union choices required"),
            1 if auto_collapse() => Ok(choices.into_iter().next().unwrap().validator),
            _ => {
                let descr = choices.iter().map(Choice::name).collect::<Vec<_>>().join(",");

                Ok(CombinedValidator::Union(Self {
                    mode,
                    choices,
                    custom_error: CustomError::build(schema, config, definitions)?.map(Box::new),
                    name: format!("{}[{descr}]", Self::EXPECTED_TYPE),
                    preselect: OnceLock::new(),
                    tag_index: OnceLock::new(),
                })
                .into())
            }
        }
    }
}

/// The members found to `quick_reject()` the input whose validation is still due, should their errors be wanted in the
/// end (no member validating): they are known to fail with nothing to show for it but these errors, and to be inert, so
/// that their validations can be put off as long as nothing they didn't run before originally may run in between --
/// the validation of a member that isn't inert (think of a validator function modifying the input) -- or else forgone.
#[derive(Default)]
struct Deferred {
    /// (choices below 64, as bits, and from 64 on)
    low: u64,
    high: Vec<usize>,
}

impl Deferred {
    fn push(&mut self, index: usize) {
        if index < 64 {
            self.low |= 1 << index;
        } else {
            self.high.push(index);
        }
    }

    fn is_empty(&self) -> bool {
        self.low == 0 && self.high.is_empty()
    }

    /// The deferred choices, in order, emptying this.
    fn take(&mut self) -> impl Iterator<Item = usize> + use<> {
        let Self { mut low, high } = std::mem::take(self);
        std::iter::from_fn(move || {
            (low != 0).then(|| {
                let index = low.trailing_zeros() as usize;
                low &= low - 1;
                index
            })
        })
        .chain(high)
    }
}

/// Union member pre-selection by a shared tag. Members that are models are typically told apart -- as far as their
/// `quick_reject()` goes -- by a strings `Literal` field under one and the same plain key (think `type` / `kind` /
/// `method`); for those (`ModelValidator::tag_fields()` / `ModelFieldsValidator::tag_probe()`), one lookup of that
/// key in the input and one of its value among all their expected strings give the verdicts of all their
/// `quick_reject()`s at once, established exactly the same way (`rejects()` mirrors what these come down to for such
/// a member: `LiteralLookup::certainly_no_match_py()` / `_json()` of the value, or the field being required, the
/// rest being checked per member by `ModelValidator::tag_reject()`), instead of member by member.
struct TagIndex {
    /// the key (that of the first indexed member: they are all the same string, `key_str`)
    key: Py<PyString>,
    key_str: Box<str>,
    /// bit `i` set: choice `i` is indexed (up to 64 choices)
    indexed: u64,
    /// of these, the ones rejecting an input where the key is missing (a required field)
    required: u64,
    /// expected string -> the indexed members expecting it
    expected: AHashMap<String, u64>,
}

impl fmt::Debug for TagIndex {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        crate::tools::debug_struct(
            f,
            "TagIndex",
            &[
                ("key", &self.key_str),
                ("indexed", &format_args!("{:#b}", self.indexed)),
                ("required", &format_args!("{:#b}", self.required)),
                ("expected", &self.expected.len()),
            ],
        )
    }
}

impl TagIndex {
    /// The index of these choices, if at least two of the first 64 can be indexed under the same key.
    fn build(py: Python<'_>, choices: &[Choice]) -> Option<Box<Self>> {
        let mut index: Option<Box<Self>> = None;
        let mut count = 0;
        for (i, choice) in choices.iter().enumerate().take(64) {
            let Some(fields) = choice.validator.tag_model().and_then(ModelValidator::tag_fields) else {
                continue;
            };
            let Some(probe) = fields.tag_probe() else {
                continue;
            };
            let Ok(key_str) = probe.key.bind(py).to_str() else {
                continue;
            };
            let index = match &mut index {
                Some(index) => {
                    if *index.key_str != *key_str {
                        continue;
                    }
                    index
                }
                None => index.insert(Box::new(Self {
                    key: probe.key.clone_ref(py),
                    key_str: key_str.into(),
                    indexed: 0,
                    required: 0,
                    expected: AHashMap::new(),
                })),
            };
            let bit = 1u64 << i;
            index.indexed |= bit;
            if probe.required {
                index.required |= bit;
            }
            for expected in probe.literal.expected_strings() {
                *index.expected.entry(expected.to_owned()).or_insert(0) |= bit;
            }
            count += 1;
        }
        // (of use if some expected string tells some indexed members apart)
        index.filter(|index| count >= 2 && index.expected.values().any(|&members| members != index.indexed))
    }

    /// The indexed members whose fields validators reject this input as far as their `tag_probe()`s go (bit set:
    /// rejected -- subject to `ModelValidator::tag_reject()`).
    fn rejects<'py>(&self, py: Python<'py>, input: &(impl Input<'py> + ?Sized)) -> u64 {
        if let Some(object) = input.as_python() {
            let Ok(dict) = object.cast_exact::<PyDict>() else {
                return 0;
            };
            match dict_item_borrowed(dict, self.key.bind(py)) {
                // (an input `StringsLiteralInput` can tell about is not the "undefined" default marker that
                // `WithDefaultValidator::quick_reject()` exempts)
                Ok(Some(value)) => self.rejects_value(StringsLiteralInput::py(value.as_any())),
                Ok(None) => self.required,
                // (for the members to run into)
                Err(_) => 0,
            }
        } else if let Some(JsonValue::Object(json_object)) = input.as_json() {
            // (the last one, as `LookupPath::json_get()`)
            match (json_object.iter().rev()).find_map(|(k, v)| (*k == *self.key_str).then_some(v)) {
                None => self.required,
                Some(value) => self.rejects_value(StringsLiteralInput::json(value)),
            }
        } else {
            0
        }
    }

    /// `rejects()` for the value of the key: `LiteralLookup::certainly_no_match()` for all the indexed members.
    fn rejects_value(&self, value: StringsLiteralInput<'_>) -> u64 {
        match value {
            StringsLiteralInput::Str(s) => self.indexed & !self.expecting(s),
            StringsLiteralInput::NoMatch => self.indexed,
            StringsLiteralInput::Unknown => 0,
        }
    }

    /// The indexed members expecting this string.
    fn expecting(&self, s: &str) -> u64 {
        self.expected.get(s).copied().unwrap_or(0)
    }
}

/// The bookkeeping of a smart mode validation, see `smart_member_result()`.
struct SmartMatch<'a> {
    errors: MaybeErrors<'a>,
    should_omit: bool,
    best_match: Option<(Py<PyAny>, Exactness, Option<usize>)>,
}

impl SmartMatch<'_> {
    /// Whether the errors of the members matter at this point (they don't once one validated, or with a custom error).
    fn wants_errors(&self) -> bool {
        self.best_match.is_none() && matches!(self.errors, MaybeErrors::Errors(_))
    }
}

/// Takes the result of the validation by the member `index` of a smart mode union into account (the body of the loop
/// over the members of `UnionValidator::validate_smart()`, kept in it); returns the final result if this is it (an
/// exact match, or an actual error).
#[allow(clippy::inline_always)]
#[inline(always)]
fn smart_member_result(
    index: usize,
    result: ValResult<Py<PyAny>>,
    state: &mut ValidationState<'_, '_>,
    SmartMatch {
        errors,
        should_omit,
        best_match,
    }: &mut SmartMatch<'_>,
) -> Option<ValResult<Py<PyAny>>> {
    match result {
        Ok(new_success) => match (state.exactness, state.fields_set_count) {
            (Some(Exactness::Exact), None) => {
                // exact match with no fields set data, return immediately
                return Some(Ok(new_success));
            }
            _ => {
                // success should always have an exactness
                debug_assert_ne!(state.exactness, None);

                let new_exactness = state.exactness.unwrap_or(Exactness::Lax);
                let new_fields_set_count = state.fields_set_count;

                // we use both the exactness and the fields_set_count to determine the best union member match
                // if fields_set_count is available for the current best match and the new candidate, we use this
                // as the primary metric. If the new fields_set_count is greater, the new candidate is better.
                // if the fields_set_count is the same, we use the exactness as a tie breaker to determine the best match.
                // if the fields_set_count is not available for either the current best match or the new candidate,
                // we use the exactness to determine the best match.
                let new_success_is_best_match: bool =
                    best_match
                        .as_ref()
                        .is_none_or(|(_, cur_exactness, cur_fields_set_count)| {
                            match (*cur_fields_set_count, new_fields_set_count) {
                                (Some(cur), Some(new)) if cur != new => cur < new,
                                _ => *cur_exactness < new_exactness,
                            }
                        });

                if new_success_is_best_match {
                    *best_match = Some((new_success, new_exactness, new_fields_set_count));
                }
            }
        },
        Err(ValError::Omit) => {
            if best_match.is_none() {
                *should_omit = true;
            }
        }
        Err(ValError::LineErrors(lines)) => {
            // if we don't yet know this validation will succeed, record the error
            if best_match.is_none() {
                errors.push(index, lines);
            }
        }
        otherwise => return Some(otherwise),
    }
    None
}

impl UnionValidator {
    /// Whether there is anything to pre-select (see the field), establishing it and the members' `may_quick_reject`
    /// flags once (these are written before the `OnceLock` completes, which every reader goes through first).
    #[inline]
    fn preselect(&self) -> bool {
        *self.preselect.get_or_init(|| {
            let mut preselect = false;
            for choice in &self.choices {
                let may_quick_reject = choice.validator.may_quick_reject();
                choice.may_quick_reject.store(may_quick_reject, Ordering::Relaxed);
                preselect |= may_quick_reject || choice.validator.tag_model().is_some();
            }
            preselect
        })
    }

    /// (`PRESELECT`: `self.preselect()`, not to weigh on unions with nothing to pre-select)
    fn validate_smart<'py, const PRESELECT: bool>(
        &self,
        py: Python<'py>,
        input: &(impl Input<'py> + ?Sized),
        state: &mut ValidationState<'_, 'py>,
    ) -> ValResult<Py<PyAny>> {
        let old_exactness = state.exactness;
        let old_fields_set_count = state.fields_set_count;

        let mut smart_match = SmartMatch {
            errors: MaybeErrors::new(self.custom_error.as_deref()),
            should_omit: false,
            best_match: None,
        };
        // see `Deferred`
        let mut deferred = Deferred::default();

        // (a subset of the indexed members -- for the input as it is when each gets looked at: established here,
        // and again after any validation that may have modified the input in place, i.e. by a member that isn't inert)
        let tag_index = if PRESELECT {
            self.tag_index
                .get_or_init(|| TagIndex::build(py, &self.choices))
                .as_deref()
        } else {
            None
        };
        let mut tag_rejects = tag_index.map_or(0, |tag_index| tag_index.rejects(py, input));

        for (index, choice) in self.choices.iter().enumerate() {
            if PRESELECT {
                // A "dominated" member: an inert model that can't come out best whatever the input, the best member so
                // far having more fields set than it may count (equal counts would go by exactness): its validation
                // would show in nothing (errors are moot by now), unless it can't be skipped (`skip_dominated()`).
                if let Some((_, _, Some(best_fields_set))) = smart_match.best_match
                    && let Some(max_fields_set) = choice.max_fields_set()
                    && max_fields_set * ModelFieldsValidator::fields_set_countings(input) < best_fields_set
                    && choice.is_inert()
                    && (choice.validator.tag_model().unwrap()).skip_dominated(py, input, state)
                {
                    continue;
                }
                // (if it may reject at all: by the shared tag first -- what `quick_reject()` would say by that
                // field, see `TagIndex` -- else by asking)
                let reject = choice.may_quick_reject.load(Ordering::Relaxed)
                    && ((index < 64
                        && tag_rejects & (1 << index) != 0
                        && (choice.validator.tag_model().unwrap()).tag_reject(input, state))
                        || choice.validator.quick_reject(input, state));
                if reject {
                    if smart_match.wants_errors() {
                        deferred.push(index);
                    }
                    continue;
                }
                if !deferred.is_empty()
                    && (!smart_match.wants_errors() || !choice.is_inert())
                    && let Some(result) = self.validate_deferred(py, input, state, &mut smart_match, &mut deferred)
                {
                    state.exactness = old_exactness;
                    state.fields_set_count = old_fields_set_count;
                    return result;
                }
            }
            state.exactness = Some(Exactness::Exact);
            state.fields_set_count = None;
            let result = choice.validator.validate(py, input, state);
            if let Some(result) = smart_member_result(index, result, state, &mut smart_match) {
                // restore any previous exactness
                state.exactness = old_exactness;
                state.fields_set_count = old_fields_set_count;
                return result;
            }
            if PRESELECT
                && let Some(tag_index) = tag_index
                && !choice.is_inert()
            {
                // (see above: that validation may have run code modifying the input, e.g. a "before" validator
                // function normalizing it in place -- the verdicts for the members still to come are those of the
                // input as it is now, as their `quick_reject()` would give them)
                tag_rejects = tag_index.rejects(py, input);
            }
        }

        // (nothing but inert validations happened since these were put off)
        if PRESELECT
            && !deferred.is_empty()
            && smart_match.wants_errors()
            && !smart_match.should_omit
            && let Some(result) = self.validate_deferred(py, input, state, &mut smart_match, &mut deferred)
        {
            state.exactness = old_exactness;
            state.fields_set_count = old_fields_set_count;
            return result;
        }

        // restore previous validation state to prepare for any future validations
        state.exactness = old_exactness;
        state.fields_set_count = old_fields_set_count;

        let SmartMatch {
            errors,
            should_omit,
            best_match,
        } = smart_match;
        if let Some((best_match, exactness, fields_set_count)) = best_match {
            state.floor_exactness(exactness);
            if let Some(count) = fields_set_count {
                state.add_fields_set(count);
            }
            return Ok(best_match);
        }
        // if there were no successful matches, but there was at least one omit, return omit instead of errors
        if should_omit {
            return Err(ValError::Omit);
        }
        // no matches, build errors
        Err(errors.into_val_error(input, &self.choices))
    }

    /// Validates the `deferred` members (see `Deferred`) while their errors are wanted, emptying it; returns the final
    /// result if one turns out to be it (not supposed to: they are known to fail).
    #[cold]
    #[inline(never)]
    fn validate_deferred<'py>(
        &self,
        py: Python<'py>,
        input: &(impl Input<'py> + ?Sized),
        state: &mut ValidationState<'_, 'py>,
        smart_match: &mut SmartMatch<'_>,
        deferred: &mut Deferred,
    ) -> Option<ValResult<Py<PyAny>>> {
        for index in deferred.take() {
            if smart_match.wants_errors() {
                state.exactness = Some(Exactness::Exact);
                state.fields_set_count = None;
                let result = self.choices[index].validator.validate(py, input, state);
                debug_assert!(
                    matches!(result, Err(ValError::LineErrors(_))),
                    "union member {index} validated an input it `quick_reject()`ed"
                );
                if let Some(result) = smart_member_result(index, result, state, smart_match) {
                    return Some(result);
                }
            }
        }
        None
    }

    fn validate_left_to_right<'py>(
        &self,
        py: Python<'py>,
        input: &(impl Input<'py> + ?Sized),
        state: &mut ValidationState<'_, 'py>,
    ) -> ValResult<Py<PyAny>> {
        let mut errors = MaybeErrors::new(self.custom_error.as_deref());

        // (every member is attempted, in order, as documented for this mode: no `quick_reject()`)
        for (index, choice) in self.choices.iter().enumerate() {
            match choice.validator.validate(py, input, state) {
                Err(ValError::LineErrors(lines)) => errors.push(index, lines),
                otherwise => return otherwise,
            }
        }

        Err(errors.into_val_error(input, &self.choices))
    }
}

impl PyGcTraverse for UnionValidator {
    fn py_gc_traverse(&self, visit: &PyVisit<'_>) -> Result<(), PyTraverseError> {
        self.choices
            .iter()
            .try_for_each(|c| c.validator.py_gc_traverse(visit))?;
        Ok(())
    }
}

impl Validator for UnionValidator {
    fn validate<'py>(
        &self,
        py: Python<'py>,
        input: &(impl Input<'py> + ?Sized),
        state: &mut ValidationState<'_, 'py>,
    ) -> ValResult<Py<PyAny>> {
        match self.mode {
            UnionMode::Smart => {
                if self.preselect() {
                    self.validate_smart::<true>(py, input, state)
                } else {
                    self.validate_smart::<false>(py, input, state)
                }
            }
            UnionMode::LeftToRight => self.validate_left_to_right(py, input, state),
        }
    }

    fn is_inert(&self, visit: &mut super::InertVisit) -> bool {
        super::all_inert(self.choices.iter().map(|c| &c.validator), visit)
    }

    fn may_quick_reject(&self) -> bool {
        self.preselect();
        (self.choices.iter()).any(|c| c.may_quick_reject.load(Ordering::Relaxed))
    }

    fn quick_reject<'py>(&self, input: &(impl Input<'py> + ?Sized), state: &mut ValidationState<'_, 'py>) -> bool {
        // all the members reject it (in which case the state is left as they left it -- see `validate()`, either
        // mode -- else as it was)
        let (exactness, allow_partial) = (state.exactness, state.allow_partial);
        self.preselect();
        let reject = (self.choices.iter())
            .all(|c| c.may_quick_reject.load(Ordering::Relaxed) && c.validator.quick_reject(input, state));
        state.exactness = exactness;
        if !reject {
            state.allow_partial = allow_partial;
        }
        reject
    }

    fn adds_fields_set(&self) -> bool {
        self.choices.iter().any(|c| c.validator.adds_fields_set())
    }

    fn get_name(&self) -> &str {
        &self.name
    }
}

/// The line errors of the choice at some index.
struct ChoiceLineErrors {
    index: usize,
    line_errors: Vec<ValLineError>,
}

enum MaybeErrors<'a> {
    Custom(&'a CustomError),
    Errors(SmallVec<[ChoiceLineErrors; SMALL_UNION_THRESHOLD]>),
}

impl<'a> MaybeErrors<'a> {
    fn new(custom_error: Option<&'a CustomError>) -> Self {
        match custom_error {
            Some(custom_error) => Self::Custom(custom_error),
            None => Self::Errors(SmallVec::new()),
        }
    }

    fn push(&mut self, index: usize, line_errors: Vec<ValLineError>) {
        match self {
            Self::Custom(_) => {}
            Self::Errors(errors) => errors.push(ChoiceLineErrors { index, line_errors }),
        }
    }

    /// The errors of the choices in (choices, not pushes) order, or the custom error.
    fn into_val_error(self, input: impl ToErrorValue, choices: &[Choice]) -> ValError {
        match self {
            Self::Custom(custom_error) => custom_error.as_val_error(input),
            Self::Errors(errors) => ValError::LineErrors(line_errors_in_choices_order(errors, choices)),
        }
    }
}

/// The line errors of `errors` in choices order, each under the location of its choice (kept out of the code generic
/// over the input type: one copy of this -- and of the sort -- is plenty).
#[inline(never)]
fn line_errors_in_choices_order(
    mut errors: SmallVec<[ChoiceLineErrors; SMALL_UNION_THRESHOLD]>,
    choices: &[Choice],
) -> Vec<ValLineError> {
    // (indices are unique: any sort gives the same order)
    errors.sort_unstable_by_key(|choice_line_errors| choice_line_errors.index);
    errors
        .into_iter()
        .flat_map(|ChoiceLineErrors { index, line_errors }| {
            let case_label = choices[index].name();
            line_errors
                .into_iter()
                .map(move |err| err.with_outer_location(case_label))
        })
        .collect()
}

#[derive(Debug)]
pub struct TaggedUnionValidator {
    discriminator: Box<Discriminator>,
    lookup: Box<LiteralLookup<Arc<CombinedValidator>>>,
    from_attributes: bool,
    custom_error: Option<CustomError>,
    tags_repr: String,
    discriminator_repr: String,
    name: String,
}

impl BuildValidator for TaggedUnionValidator {
    const EXPECTED_TYPE: &'static str = "tagged-union";

    fn build(
        schema: &Bound<'_, PyDict>,
        config: Option<&Bound<'_, PyDict>>,
        definitions: &mut DefinitionsBuilder<Arc<CombinedValidator>>,
    ) -> PyResult<Arc<CombinedValidator>> {
        let py = schema.py();
        let discriminator = Discriminator::new(&schema.get_as_req(intern!(py, "discriminator"))?)?;
        let discriminator_repr = discriminator.to_string_py(py)?;

        let choices = PyDict::new(py);
        let mut tags_repr = String::with_capacity(50);
        let mut descr = String::with_capacity(50);
        let mut first = true;
        let schema_choices: Bound<PyDict> = schema.get_as_req(intern!(py, "choices"))?;
        let mut lookup_map = Vec::with_capacity(choices.len());
        for (choice_key, choice_schema) in schema_choices {
            let validator = build_validator(&choice_schema, config, definitions)?;
            let tag_repr = choice_key.repr()?.to_string();
            if first {
                first = false;
                write!(tags_repr, "{tag_repr}").unwrap();
                descr.push_str(validator.get_name());
            } else {
                write!(tags_repr, ", {tag_repr}").unwrap();
                // no spaces in get_name() output to make loc easy to read
                write!(descr, ",{}", validator.get_name()).unwrap();
            }
            lookup_map.push((choice_key, validator));
        }

        let lookup = Box::new(LiteralLookup::new(py, lookup_map.into_iter())?);

        let key = intern!(py, "from_attributes");
        let from_attributes = schema_or_config(schema, config, key, key)?.unwrap_or(true);

        Ok(CombinedValidator::TaggedUnion(Box::new(Self {
            discriminator: Box::new(discriminator),
            lookup,
            from_attributes,
            custom_error: CustomError::build(schema, config, definitions)?,
            tags_repr,
            discriminator_repr,
            name: format!("{}[{descr}]", Self::EXPECTED_TYPE),
        }))
        .into())
    }
}

impl_py_gc_traverse!(TaggedUnionValidator { discriminator, lookup });

impl Validator for TaggedUnionValidator {
    fn validate<'py>(
        &self,
        py: Python<'py>,
        input: &(impl Input<'py> + ?Sized),
        state: &mut ValidationState<'_, 'py>,
    ) -> ValResult<Py<PyAny>> {
        match &*self.discriminator {
            Discriminator::LookupPaths(lookup_paths) => {
                let from_attributes = state.extra().from_attributes.unwrap_or(self.from_attributes);
                let dict = input.validate_model_fields(state.strict_or(false), from_attributes)?;
                // note this methods returns PyResult<Option<(data, data)>>, the outer Err is just for
                // errors when getting attributes which should be "raised"
                let Some(tag_result) = lookup_paths.iter().find_map(|path| dict.get_item(path).transpose()) else {
                    return Err(self.tag_not_found(input));
                };
                let tag = tag_result?;
                self.find_call_validator(py, &tag.borrow_input().to_object(py)?, input, state)
            }
            Discriminator::Function(func) => {
                let tag: Py<PyAny> = func.call1(py, (input.to_object(py)?,))?;
                if tag.is_none(py) {
                    Err(self.tag_not_found(input))
                } else {
                    self.find_call_validator(py, tag.bind(py), input, state)
                }
            }
        }
    }

    fn is_inert(&self, visit: &mut super::InertVisit) -> bool {
        // (a discriminator function gets called)
        matches!(*self.discriminator, Discriminator::LookupPaths(_)) && super::all_inert(&self.lookup.values, visit)
    }

    fn adds_fields_set(&self) -> bool {
        self.lookup.values.iter().any(|v| v.adds_fields_set())
    }

    fn get_name(&self) -> &str {
        &self.name
    }
}

impl TaggedUnionValidator {
    fn find_call_validator<'py>(
        &self,
        py: Python<'py>,
        tag: &Bound<'py, PyAny>,
        input: &(impl Input<'py> + ?Sized),
        state: &mut ValidationState<'_, 'py>,
    ) -> ValResult<Py<PyAny>> {
        if let Ok(Some((tag, validator))) = self.lookup.validate(py, tag) {
            return match validator.validate(py, input, state) {
                Ok(res) => Ok(res),
                Err(err) => Err(err.with_outer_location(tag)),
            };
        }
        match self.custom_error {
            Some(ref custom_error) => Err(custom_error.as_val_error(input)),
            None => Err(ValError::new(
                ErrorType::UnionTagInvalid {
                    discriminator: self.discriminator_repr.clone(),
                    tag: tag.to_string(),
                    expected_tags: self.tags_repr.clone(),
                    context: None,
                },
                input,
            )),
        }
    }

    fn tag_not_found<'py>(&self, input: &(impl Input<'py> + ?Sized)) -> ValError {
        match self.custom_error {
            Some(ref custom_error) => custom_error.as_val_error(input),
            None => ValError::new(
                ErrorType::UnionTagNotFound {
                    discriminator: self.discriminator_repr.clone(),
                    context: None,
                },
                input,
            ),
        }
    }
}
