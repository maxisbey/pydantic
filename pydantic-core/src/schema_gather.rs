//! Rust port of the core schema traversal in `pydantic._internal._schema_gather`.
//!
//! The Python implementation remains the specification (and the fallback): whenever anything
//! unexpected is encountered here (non-dict schemas, missing keys, missing definitions, ...),
//! `None` is returned and the caller runs the Python implementation, which then produces the
//! exact same result or exception it always did. The traversal never mutates the schema, so
//! bailing out half way is always safe.
//!
//! The Python implementation is recursive; this port performs the exact same depth-first
//! traversal (same visiting order, which matters for the results) using an explicit work stack,
//! so that deeply nested schemas can't overflow the (possibly small, for non-main threads) stack.
use std::collections::hash_map::Entry;

use pyo3::intern;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyString, PyTuple};
use pyo3::{CastError, PyErr};
use smallvec::SmallVec;

use crate::tools::{BuildHashMap, build_map_with_capacity};

/// Nesting depth after which the Python implementation is used instead, to raise the
/// `RecursionError` it may raise with pathologically nested schemas.
const MAX_DEPTH: usize = 256;

/// Marker error: fall back to the Python implementation.
struct Fallback;

impl From<PyErr> for Fallback {
    fn from(_: PyErr) -> Self {
        Fallback
    }
}

impl From<CastError<'_, '_>> for Fallback {
    fn from(_: CastError<'_, '_>) -> Self {
        Fallback
    }
}

type GatherResult<T = ()> = Result<T, Fallback>;

/// The child schemas of a schema, in the order the Python implementation traverses them.
type Children<'py> = SmallVec<[Bound<'py, PyAny>; 8]>;

/// The Python implementation uses plain iteration; only lists and tuples are supported here,
/// anything else falls back to Python.
fn extend_from_list_or_tuple<'py>(children: &mut Children<'py>, iterable: &Bound<'py, PyAny>) -> GatherResult {
    if let Ok(list) = iterable.cast_exact::<PyList>() {
        children.extend(list.iter());
    } else if let Ok(tuple) = iterable.cast_exact::<PyTuple>() {
        children.extend(tuple.iter());
    } else {
        return Err(Fallback);
    }
    Ok(())
}

/// `if key in schema: children.append(schema[key])`
fn child_optional<'py>(
    children: &mut Children<'py>,
    schema: &Bound<'py, PyDict>,
    key: &Bound<'py, PyString>,
) -> GatherResult {
    if let Some(s) = schema.get_item(key)? {
        children.push(s);
    }
    Ok(())
}

/// `children.append(schema[key])`
fn child_required<'py>(
    children: &mut Children<'py>,
    schema: &Bound<'py, PyDict>,
    key: &Bound<'py, PyString>,
) -> GatherResult {
    match schema.get_item(key)? {
        Some(s) => children.push(s),
        None => return Err(Fallback),
    }
    Ok(())
}

/// `if key in schema: children.extend(schema[key])`
fn children_optional<'py>(
    children: &mut Children<'py>,
    schema: &Bound<'py, PyDict>,
    key: &Bound<'py, PyString>,
) -> GatherResult {
    match schema.get_item(key)? {
        Some(items) => extend_from_list_or_tuple(children, &items),
        None => Ok(()),
    }
}

/// `children.extend(schema[key])`
fn children_required<'py>(
    children: &mut Children<'py>,
    schema: &Bound<'py, PyDict>,
    key: &Bound<'py, PyString>,
) -> GatherResult {
    match schema.get_item(key)? {
        Some(items) => extend_from_list_or_tuple(children, &items),
        None => Err(Fallback),
    }
}

/// `children.extend(schema[key].values())` (only for dicts, fallback otherwise).
fn children_values_required<'py>(
    children: &mut Children<'py>,
    schema: &Bound<'py, PyDict>,
    key: &Bound<'py, PyString>,
) -> GatherResult {
    match schema.get_item(key)? {
        Some(items) => {
            // (iterating the dict directly, in order, rather than materializing `.values()` as a list)
            let items = items.cast_exact::<PyDict>()?;
            children.reserve(items.len());
            for (_, value) in items.iter() {
                children.push(value);
            }
            Ok(())
        }
        None => Err(Fallback),
    }
}

/// `children.extend(s['schema'] for s in schema['arguments_schema'])`
fn children_arguments<'py>(children: &mut Children<'py>, schema: &Bound<'py, PyDict>) -> GatherResult {
    let py = schema.py();
    match schema.get_item(intern!(py, "arguments_schema"))? {
        Some(arguments) => {
            let mut parameters = Children::new();
            extend_from_list_or_tuple(&mut parameters, &arguments)?;
            for parameter in &parameters {
                child_required(children, parameter.cast_exact::<PyDict>()?, intern!(py, "schema"))?;
            }
            Ok(())
        }
        None => Err(Fallback),
    }
}

/// Collect the child schemas of `schema` (of type `schema_type`, anything but `'definition-ref'`),
/// in the order the Python implementation traverses them (not including the `'serialization'` schema).
fn collect_child_schemas<'py>(
    children: &mut Children<'py>,
    schema: &Bound<'py, PyDict>,
    schema_type: &str,
) -> GatherResult {
    let py = schema.py();
    match schema_type {
        "definitions" => {
            child_required(children, schema, intern!(py, "schema"))?;
            children_required(children, schema, intern!(py, "definitions"))?;
        }
        "list" | "set" | "frozenset" | "generator" => {
            child_optional(children, schema, intern!(py, "items_schema"))?;
        }
        "tuple" => {
            children_optional(children, schema, intern!(py, "items_schema"))?;
        }
        "dict" => {
            child_optional(children, schema, intern!(py, "keys_schema"))?;
            child_optional(children, schema, intern!(py, "values_schema"))?;
        }
        "union" => {
            let Some(choices) = schema.get_item(intern!(py, "choices"))? else {
                return Err(Fallback);
            };
            let mut items = Children::new();
            extend_from_list_or_tuple(&mut items, &choices)?;
            // `choice[0] if isinstance(choice, tuple) else choice`:
            for choice in items {
                if let Ok(tuple) = choice.cast_exact::<PyTuple>() {
                    children.push(tuple.get_item(0)?);
                } else if choice.cast::<PyTuple>().is_ok() {
                    children.push(choice.get_item(0)?);
                } else {
                    children.push(choice);
                }
            }
        }
        "tagged-union" => {
            children_values_required(children, schema, intern!(py, "choices"))?;
        }
        "chain" => {
            children_required(children, schema, intern!(py, "steps"))?;
        }
        "lax-or-strict" => {
            child_required(children, schema, intern!(py, "lax_schema"))?;
            child_required(children, schema, intern!(py, "strict_schema"))?;
        }
        "json-or-python" => {
            child_required(children, schema, intern!(py, "json_schema"))?;
            child_required(children, schema, intern!(py, "python_schema"))?;
        }
        "model-fields" | "typed-dict" => {
            child_optional(children, schema, intern!(py, "extras_schema"))?;
            children_optional(children, schema, intern!(py, "computed_fields"))?;
            children_values_required(children, schema, intern!(py, "fields"))?;
        }
        "dataclass-args" => {
            children_optional(children, schema, intern!(py, "computed_fields"))?;
            children_required(children, schema, intern!(py, "fields"))?;
        }
        "arguments" => {
            children_arguments(children, schema)?;
            child_optional(children, schema, intern!(py, "var_args_schema"))?;
            child_optional(children, schema, intern!(py, "var_kwargs_schema"))?;
        }
        "arguments-v3" => {
            children_arguments(children, schema)?;
        }
        "call" => {
            child_required(children, schema, intern!(py, "arguments_schema"))?;
            child_optional(children, schema, intern!(py, "return_schema"))?;
        }
        "computed-field" => {
            child_required(children, schema, intern!(py, "return_schema"))?;
        }
        "function-before" => {
            child_optional(children, schema, intern!(py, "schema"))?;
            child_optional(children, schema, intern!(py, "json_schema_input_schema"))?;
        }
        "function-plain" => {
            child_optional(children, schema, intern!(py, "return_schema"))?;
            child_optional(children, schema, intern!(py, "json_schema_input_schema"))?;
        }
        "function-wrap" => {
            child_optional(children, schema, intern!(py, "return_schema"))?;
            child_optional(children, schema, intern!(py, "schema"))?;
            child_optional(children, schema, intern!(py, "json_schema_input_schema"))?;
        }
        _ => {
            child_optional(children, schema, intern!(py, "schema"))?;
        }
    }
    Ok(())
}

/// A unit of (depth-first) traversal work.
enum Work<'py> {
    /// `traverse_schema(schema)`.
    Visit(Bound<'py, PyAny>),
    /// The part of `traverse_schema()` / `traverse_definition_ref()` running once the child schemas
    /// (and the `'serialization'` schema) are traversed: handle the metadata, and close the span of
    /// encountered references of this schema.
    Finish {
        schema: Bound<'py, PyDict>,
        span_index: usize,
        traverse_metadata: bool,
    },
}

struct GatherCtx<'a, 'py> {
    py: Python<'py>,
    definitions: &'a Bound<'py, PyDict>,
    /// `id()`s of definitions known to not contain `'definition-ref'` schemas or deferred
    /// discriminators, which don't need to be traversed (any Python container, `None` if empty).
    leaf_schema_ids: Option<&'a Bound<'py, PyAny>>,
    deferred_discriminator_schemas: Bound<'py, PyList>,
    /// definition reference -> `'definition-ref'` schema (inlining candidate) or `None`.
    collected_references: Bound<'py, PyDict>,
    /// `id(schema)` -> index into `spans`.
    visited: BuildHashMap<usize, usize>,
    /// Spans in `encountered_refs` of every visited schema (`end == usize::MAX` while being traversed).
    spans: Vec<(usize, usize)>,
    encountered_refs: Vec<Bound<'py, PyAny>>,
    stack: Vec<Work<'py>>,
    /// Current nesting depth (number of `Work::Finish` on the stack), i.e. the recursion depth
    /// of the Python implementation.
    depth: usize,
}

impl<'py> GatherCtx<'_, 'py> {
    fn run(&mut self, schema: &Bound<'py, PyAny>) -> GatherResult {
        self.stack.push(Work::Visit(schema.clone()));
        while let Some(work) = self.stack.pop() {
            match work {
                Work::Visit(schema) => self.visit(schema)?,
                Work::Finish {
                    schema,
                    span_index,
                    traverse_metadata,
                } => {
                    if traverse_metadata {
                        self.traverse_metadata(&schema)?;
                    }
                    self.spans[span_index].1 = self.encountered_refs.len();
                    self.depth -= 1;
                }
            }
        }
        Ok(())
    }

    fn traverse_metadata(&mut self, schema: &Bound<'py, PyDict>) -> GatherResult {
        if let Some(meta) = schema.get_item(intern!(self.py, "metadata"))? {
            if meta.is_none() {
                return Ok(());
            }
            let key = intern!(self.py, "pydantic_internal_union_discriminator");
            let contains = match meta.cast_exact::<PyDict>() {
                Ok(meta_dict) => meta_dict.contains(key)?,
                Err(_) => meta.contains(key)?,
            };
            if contains {
                self.deferred_discriminator_schemas.append(schema)?;
            }
        }
        Ok(())
    }

    /// The "pre-order" part of `traverse_schema()`: bookkeeping, and scheduling the traversal of the
    /// child schemas (in order), the `'serialization'` schema and the `Finish` work.
    fn visit(&mut self, schema: Bound<'py, PyAny>) -> GatherResult {
        let py = self.py;
        let schema_id = schema.as_ptr() as usize;
        let span_index = match self.visited.entry(schema_id) {
            Entry::Occupied(entry) => {
                // The schema object was already traversed (or is currently being traversed, in which case
                // the end index is not set yet). Re-traversing per path can result in exponential blowup
                // with highly interconnected models, so instead mark every definition reference encountered
                // during its traversal as non-inlinable, as if they were encountered again:
                let (start, end) = self.spans[*entry.get()];
                let end = if end == usize::MAX {
                    self.encountered_refs.len()
                } else {
                    end
                };
                for schema_ref in &self.encountered_refs[start..end] {
                    self.collected_references.set_item(schema_ref, py.None())?;
                }
                return Ok(());
            }
            Entry::Vacant(entry) => {
                let span_index = self.spans.len();
                entry.insert(span_index);
                self.spans.push((self.encountered_refs.len(), usize::MAX));
                span_index
            }
        };

        let schema = schema.cast_into_exact::<PyDict>().map_err(|_| Fallback)?;
        let Some(schema_type) = schema.get_item(intern!(py, "type"))? else {
            return Err(Fallback);
        };
        let schema_type = schema_type.cast_exact::<PyString>()?.to_str()?;

        // Work is popped from the stack, so pushed in reverse order:
        // child schemas (in order), then the `'serialization'` schema, then `Finish`.
        let mut children = Children::new();
        let mut traverse_metadata = true;
        if schema_type == "definition-ref" {
            let Some(schema_ref) = schema.get_item(intern!(py, "schema_ref"))? else {
                return Err(Fallback);
            };
            // only exact strings are guaranteed to hash / compare like the Python implementation does
            schema_ref.cast_exact::<PyString>()?;
            self.encountered_refs.push(schema_ref.clone());

            if !self.collected_references.contains(&schema_ref)? {
                let definition = match self.definitions.get_item(&schema_ref)? {
                    Some(definition) if !definition.is_none() => definition,
                    // `MissingDefinitionError`, raised by the Python implementation:
                    _ => return Err(Fallback),
                };
                // The `'definition-ref'` schema was only encountered once, make it
                // a candidate to be inlined:
                self.collected_references.set_item(&schema_ref, &schema)?;
                let is_leaf = match self.leaf_schema_ids {
                    // `id(definition) in leaf_schema_ids`:
                    Some(leaf_schema_ids) => leaf_schema_ids.contains(definition.as_ptr() as usize)?,
                    None => false,
                };
                if !is_leaf {
                    children.push(definition);
                }
                child_optional(&mut children, &schema, intern!(py, "serialization"))?;
            } else {
                // The `'definition-ref'` schema was already encountered, meaning
                // the previously encountered schema (and this one) can't be inlined
                // (and its serialization schema / metadata are't considered):
                self.collected_references.set_item(&schema_ref, py.None())?;
                traverse_metadata = false;
            }
        } else {
            collect_child_schemas(&mut children, &schema, schema_type)?;
            child_optional(&mut children, &schema, intern!(py, "serialization"))?;
        }

        if self.depth >= MAX_DEPTH {
            return Err(Fallback);
        }
        self.depth += 1;
        self.stack.push(Work::Finish {
            schema,
            span_index,
            traverse_metadata,
        });
        self.stack.extend(children.into_iter().rev().map(Work::Visit));
        Ok(())
    }
}

/// How `finalize_schema()` handles a collected definition reference (`_inlining_behavior()` in
/// `pydantic._internal._generate_schema`, extended with the "not inlinable" case).
enum Inlining {
    /// Replace the (only) `'definition-ref'` schema by the definition.
    Inline,
    /// Keep the definition (referenced more than once, or the reference has a serialization schema / metadata).
    Keep,
    /// Anything else (`'preserve_metadata'`, unexpected metadata): handled by the Python implementation.
    Other,
}

/// `_inlining_behavior(def_ref)` for a collected reference (`None`: not inlinable).
fn inlining_behavior(py: Python<'_>, def_ref: &Bound<'_, PyAny>) -> GatherResult<Inlining> {
    if def_ref.is_none() {
        return Ok(Inlining::Keep);
    }
    let def_ref = def_ref.cast_exact::<PyDict>()?;
    if def_ref.contains(intern!(py, "serialization"))? {
        return Ok(Inlining::Keep);
    }
    match def_ref.get_item(intern!(py, "metadata"))? {
        None => Ok(Inlining::Inline),
        Some(metadata) => {
            if !metadata.is_truthy()? {
                Ok(Inlining::Inline)
            } else if metadata.len()? == 1 && metadata.contains(intern!(py, "pydantic_internal_union_discriminator"))? {
                Ok(Inlining::Other)
            } else {
                Ok(Inlining::Keep)
            }
        }
    }
}

/// The inlinable `'definition-ref'` schemas and the definitions to replace them with.
type InlinePlan<'py> = SmallVec<[(Bound<'py, PyDict>, Bound<'py, PyDict>); 8]>;

/// See `_inline_definitions()`: returns the `'definition-ref'` schemas to inline (with their definition) and
/// the list of definitions to keep (in order), or `None` if any referenced definition is missing or a
/// `'definition-ref'` schema itself (`_resolve_definition()` is then more than `definitions[ref]`, and can
/// fail) or if a reference needs the `'preserve_metadata'` handling. Nothing is mutated here.
fn plan_inlining<'py>(
    py: Python<'py>,
    definitions: &Bound<'py, PyDict>,
    collected_references: &Bound<'py, PyDict>,
) -> GatherResult<Option<(InlinePlan<'py>, Bound<'py, PyList>)>> {
    let type_key = intern!(py, "type");
    let mut to_inline = InlinePlan::new();
    let remaining = PyList::empty(py);
    for (schema_ref, def_ref) in collected_references.iter() {
        let Some(definition) = definitions.get_item(&schema_ref)? else {
            return Ok(None);
        };
        let definition = definition.cast_into_exact::<PyDict>().map_err(|_| Fallback)?;
        let Some(definition_type) = definition.get_item(type_key)? else {
            return Ok(None);
        };
        if definition_type.cast_exact::<PyString>()? == "definition-ref" {
            return Ok(None);
        }
        match inlining_behavior(py, &def_ref)? {
            Inlining::Inline => {
                let def_ref = def_ref.cast_into_exact::<PyDict>().map_err(|_| Fallback)?;
                to_inline.push((def_ref, definition));
            }
            Inlining::Keep => remaining.append(definition)?,
            Inlining::Other => return Ok(None),
        }
    }
    Ok(Some((to_inline, remaining)))
}

/// Traverse the core schema and definitions and return the necessary information for schema cleaning,
/// as a `(collected_references, deferred_discriminator_schemas)` tuple.
///
/// Definitions whose `id()` is in `leaf_schema_ids` are not traversed (see the Python implementation).
///
/// Returns `None` if the Python implementation should be used instead (see the module docs).
#[pyfunction(signature = (schema, definitions, leaf_schema_ids = None))]
pub fn _gather_schemas_for_cleaning<'py>(
    py: Python<'py>,
    schema: &Bound<'py, PyAny>,
    definitions: &Bound<'py, PyAny>,
    leaf_schema_ids: Option<&Bound<'py, PyAny>>,
) -> PyResult<Option<(Bound<'py, PyDict>, Bound<'py, PyList>)>> {
    let Ok(definitions) = definitions.cast_exact::<PyDict>() else {
        return Ok(None);
    };
    // no need to call `__contains__` on empty containers (common case, e.g. the `frozenset()` default):
    let leaf_schema_ids = leaf_schema_ids.filter(|ids| ids.len().map_or(true, |len| len > 0));
    let mut ctx = GatherCtx {
        py,
        definitions,
        leaf_schema_ids,
        deferred_discriminator_schemas: PyList::empty(py),
        collected_references: PyDict::new(py),
        // typical model schemas have tens to hundreds of nodes; start big enough to avoid the first few rehashes
        visited: build_map_with_capacity(256),
        spans: Vec::with_capacity(256),
        encountered_refs: Vec::new(),
        stack: Vec::with_capacity(64),
        depth: 0,
    };
    match ctx.run(schema) {
        Ok(()) => Ok(Some((ctx.collected_references, ctx.deferred_discriminator_schemas))),
        Err(Fallback) => Ok(None),
    }
}

/// The definitions inlining step of schema cleaning (`_Definitions.finalize_schema()` in
/// `pydantic._internal._generate_schema`, which remains the reference implementation) in its most common
/// case: no deferred discriminator, and no referenced definition being a `'definition-ref'` schema itself.
///
/// Given the `definitions` and a gather result, inlinable `'definition-ref'` schemas are replaced (in place)
/// by their definition and the list of definitions to keep (in order) is returned. In any other case,
/// `None` is returned (before anything is mutated) and the Python implementation should be used instead.
#[pyfunction]
pub fn _inline_definitions<'py>(
    py: Python<'py>,
    definitions: &Bound<'py, PyAny>,
    collected_references: &Bound<'py, PyAny>,
    deferred_discriminator_schemas: &Bound<'py, PyAny>,
) -> PyResult<Option<Bound<'py, PyList>>> {
    let (Ok(definitions), Ok(collected_references)) = (
        definitions.cast_exact::<PyDict>(),
        collected_references.cast_exact::<PyDict>(),
    ) else {
        return Ok(None);
    };
    if deferred_discriminator_schemas.len()? != 0 {
        return Ok(None);
    }
    let Ok(Some((to_inline, remaining))) = plan_inlining(py, definitions, collected_references) else {
        return Ok(None);
    };
    // `inlinable_def_ref.clear(); inlinable_def_ref.update(self._resolve_definition(...))`:
    for (def_ref, definition) in &to_inline {
        def_ref.clear();
        def_ref.update(definition.as_mapping())?;
    }
    Ok(Some(remaining))
}
