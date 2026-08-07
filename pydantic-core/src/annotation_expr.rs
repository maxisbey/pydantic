//! Evaluation of string annotations without compiling them.
//!
//! String annotations (`from __future__ import annotations`, explicit forward references) are evaluated by the
//! `typing` module by compiling them into a code object (`compile(arg, '<string>', 'eval')`), which is by far
//! the most expensive step of the evaluation of an annotation seen for the first time (~10-20 µs), and then
//! evaluating this code with the relevant globals and locals.
//!
//! `_parse_annotation_expression(arg)` parses the small subset of the Python expression grammar annotations
//! are made of in practice -- names, constants, subscripts, calls with positional and keyword arguments, tuple
//! and list displays and the `|` operator -- into an `AnnotationExpression` object (or returns `None` for
//! anything else, or for anything that would not evaluate exactly like the compiled code: non-ASCII source,
//! string literals with escape sequences, unusual number literals, keywords, ...).
//!
//! `AnnotationExpression.evaluate(globalns, localns, builtins, context)` then evaluates it exactly like the
//! code evaluation would (`LOAD_NAME` name resolution in the given exact dictionaries, same operations through
//! the same abstract object protocols, in the same order, same constants), *provided* that the objects being
//! subscripted, called or combined with `|` are known (see `AnnotationEvalContext`) to behave identically when
//! not invoked from the frame of the compiled code (i.e. they don't inspect the calling frames, e.g. to emit
//! warnings): if not, the `context.unsupported` sentinel is returned instead (before that operation happens; the
//! caller then falls back to the code evaluation).
//!
//! This is CPython specific (a private type lookup function and the layout of method descriptors are used).
use std::collections::{HashMap, HashSet};
use std::ffi::CString;

use pyo3::exceptions::PyNameError;
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyDict, PyFrozenSet, PyList, PyModule, PyString, PyTuple, PyType};
use pyo3::{ffi, intern};

unsafe extern "C" {
    // Declared in `Include/cpython/object.h` (not exposed by `pyo3-ffi`): looks up a name in the MRO of a type
    // (through the type attribute cache), without invoking descriptors and without setting an exception.
    // Returns a borrowed reference, or null if the name isn't present.
    fn _PyType_Lookup(tp: *mut ffi::PyTypeObject, name: *mut ffi::PyObject) -> *mut ffi::PyObject;
}

/// Python keywords (`None`, `True` and `False` are handled as constants; soft keywords are plain names in an
/// expression). `__debug__` is included: it compiles to a constant, not to a name lookup.
const KEYWORDS: &[&str] = &[
    "and",
    "as",
    "assert",
    "async",
    "await",
    "break",
    "class",
    "continue",
    "def",
    "del",
    "elif",
    "else",
    "except",
    "finally",
    "for",
    "from",
    "global",
    "if",
    "import",
    "in",
    "is",
    "lambda",
    "nonlocal",
    "not",
    "or",
    "pass",
    "raise",
    "return",
    "try",
    "while",
    "with",
    "yield",
    "__debug__",
];

/// The maximum nesting depth of the parsed expressions (anything deeper is left to the compiler).
const MAX_DEPTH: usize = 32;

type NodeId = usize;

enum Node {
    /// A name to look up (interned string, as names of code objects are).
    Name(Py<PyString>),
    /// A constant (`None`, `True`, `False`, `...`, numbers, strings, and tuples only made of constants,
    /// as folded by the compiler).
    Const(Py<PyAny>),
    Tuple(Vec<NodeId>),
    List(Vec<NodeId>),
    /// `left | right`
    BitOr(NodeId, NodeId),
    /// `value[index]`
    Subscript(NodeId, NodeId),
    Call {
        func: NodeId,
        args: Vec<NodeId>,
        kwargs: Vec<(Py<PyString>, NodeId)>,
    },
}

/// A parsed string annotation, see `evaluate()`.
#[pyclass(module = "pydantic_core._pydantic_core", name = "_AnnotationExpression", frozen)]
pub struct AnnotationExpression {
    nodes: Vec<Node>,
    root: NodeId,
    source: Py<PyString>,
}

// ---------------------------------------------------------------------------------------------------------------
// Tokenizer

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Tok<'a> {
    Name(&'a str),
    Int(&'a str),
    Float(&'a str),
    /// The (raw, escape sequences free) contents of a string literal.
    Str(&'a str),
    Ellipsis,
    LBracket,
    RBracket,
    LParen,
    RParen,
    Comma,
    Pipe,
    Equal,
    Minus,
    End,
}

/// Split `src` into tokens, or `None` if anything outside of the supported subset is found.
fn tokenize(src: &str) -> Option<Vec<Tok<'_>>> {
    let bytes = src.as_bytes();
    // Leading whitespace is an `IndentationError` for the compiler; empty source a `SyntaxError`:
    if bytes.is_empty() || bytes[0] == b' ' || bytes[0] == b'\t' {
        return None;
    }
    let mut toks = Vec::new();
    let mut i = 0;
    while i < bytes.len() {
        let c = bytes[i];
        match c {
            b' ' | b'\t' => {
                i += 1;
            }
            b'A'..=b'Z' | b'a'..=b'z' | b'_' => {
                let start = i;
                while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                    i += 1;
                }
                // A string prefix (`b'...'`, `f"..."`, ...) or any other unsupported construct:
                if i < bytes.len() && (bytes[i] == b'\'' || bytes[i] == b'"') {
                    return None;
                }
                let name = &src[start..i];
                if KEYWORDS.contains(&name) {
                    return None;
                }
                toks.push(Tok::Name(name));
            }
            b'0'..=b'9' => {
                let start = i;
                while i < bytes.len() && bytes[i].is_ascii_digit() {
                    i += 1;
                }
                let mut is_float = false;
                if i < bytes.len() && bytes[i] == b'.' {
                    // Only the plain `digits.digits` form of floats:
                    i += 1;
                    let frac_start = i;
                    while i < bytes.len() && bytes[i].is_ascii_digit() {
                        i += 1;
                    }
                    if i == frac_start {
                        return None;
                    }
                    is_float = true;
                }
                // Exponents, imaginary literals, underscores, other bases, `1if` oddities, ...:
                if i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_' || bytes[i] == b'.') {
                    return None;
                }
                let text = &src[start..i];
                if is_float {
                    toks.push(Tok::Float(text));
                } else {
                    // Leading zeros in a non-zero decimal literal are a `SyntaxError` (and `00` is left aside too):
                    if text.len() > 1 && text.starts_with('0') {
                        return None;
                    }
                    toks.push(Tok::Int(text));
                }
            }
            b'\'' | b'"' => {
                let quote = c;
                let start = i + 1;
                i += 1;
                loop {
                    if i >= bytes.len() {
                        return None;
                    }
                    let d = bytes[i];
                    if d == quote {
                        break;
                    }
                    // Escape sequences and (for single quoted strings, invalid) line breaks are left aside:
                    if d == b'\\' || d == b'\n' || d == b'\r' {
                        return None;
                    }
                    i += 1;
                }
                let contents = &src[start..i];
                i += 1;
                // Triple quoted strings (`'''...'''`, or `''` followed by a quote) and implicit concatenations
                // are left aside: after a string, no other string may follow.
                let mut j = i;
                while j < bytes.len() && (bytes[j] == b' ' || bytes[j] == b'\t') {
                    j += 1;
                }
                if j < bytes.len() && (bytes[j] == b'\'' || bytes[j] == b'"') {
                    return None;
                }
                toks.push(Tok::Str(contents));
            }
            b'.' => {
                // Only `...` (not followed by a 4th dot or a digit); attribute accesses and `.5` floats are
                // left aside.
                if !bytes[i..].starts_with(b"...")
                    || (i + 3 < bytes.len() && (bytes[i + 3] == b'.' || bytes[i + 3].is_ascii_digit()))
                {
                    return None;
                }
                toks.push(Tok::Ellipsis);
                i += 3;
            }
            b'[' => {
                toks.push(Tok::LBracket);
                i += 1;
            }
            b']' => {
                toks.push(Tok::RBracket);
                i += 1;
            }
            b'(' => {
                toks.push(Tok::LParen);
                i += 1;
            }
            b')' => {
                toks.push(Tok::RParen);
                i += 1;
            }
            b',' => {
                toks.push(Tok::Comma);
                i += 1;
            }
            b'|' => {
                // (`|=` can't appear in an expression anyway)
                toks.push(Tok::Pipe);
                i += 1;
            }
            b'=' => {
                if i + 1 < bytes.len() && bytes[i + 1] == b'=' {
                    return None;
                }
                toks.push(Tok::Equal);
                i += 1;
            }
            b'-' => {
                toks.push(Tok::Minus);
                i += 1;
            }
            // Anything else: non-ASCII source (identifiers are NFKC-normalized by the parser), other operators,
            // comments, line breaks, dict/set displays, ...
            _ => return None,
        }
    }
    toks.push(Tok::End);
    Some(toks)
}

// ---------------------------------------------------------------------------------------------------------------
// Parser

struct Parser<'a, 'py> {
    py: Python<'py>,
    toks: Vec<Tok<'a>>,
    pos: usize,
    nodes: Vec<Node>,
    depth: usize,
}

/// Whether the compiler interns such a string constant (see `all_name_chars()` in `Objects/codeobject.c`).
fn all_name_chars(s: &str) -> bool {
    s.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_')
}

impl<'a, 'py> Parser<'a, 'py> {
    fn peek(&self) -> Tok<'a> {
        // (the tokens end with `Tok::End`, on which every parsing method stops; saturating for robustness)
        self.toks.get(self.pos).copied().unwrap_or(Tok::End)
    }

    fn peek_second(&self) -> Tok<'a> {
        self.toks.get(self.pos + 1).copied().unwrap_or(Tok::End)
    }

    fn next(&mut self) -> Tok<'a> {
        let tok = self.peek();
        self.pos += 1;
        tok
    }

    fn expect(&mut self, tok: Tok<'a>) -> Option<()> {
        if self.next() == tok { Some(()) } else { None }
    }

    fn push(&mut self, node: Node) -> NodeId {
        self.nodes.push(node);
        self.nodes.len() - 1
    }

    fn enter(&mut self) -> Option<()> {
        self.depth += 1;
        if self.depth > MAX_DEPTH { None } else { Some(()) }
    }

    fn leave(&mut self) {
        self.depth -= 1;
    }

    /// `expr := primary ('|' primary)*`
    fn expr(&mut self) -> Option<NodeId> {
        self.enter()?;
        let mut left = self.primary()?;
        while self.peek() == Tok::Pipe {
            self.next();
            let right = self.primary()?;
            left = self.push(Node::BitOr(left, right));
        }
        self.leave();
        Some(left)
    }

    /// `primary := atom trailer*`, `trailer := '[' subscript ']' | '(' arguments ')'`
    fn primary(&mut self) -> Option<NodeId> {
        let mut node = self.atom()?;
        loop {
            match self.peek() {
                Tok::LBracket | Tok::LParen
                    if matches!(self.nodes[node], Node::Const(_) | Node::Tuple(_) | Node::List(_)) =>
                {
                    // Subscripting or calling a constant or a display is left to the compiler: it may fold it, or emit
                    // a `SyntaxWarning` ("perhaps you missed a comma?").
                    return None;
                }
                Tok::LBracket => {
                    self.next();
                    let index = self.subscript()?;
                    node = self.push(Node::Subscript(node, index));
                }
                Tok::LParen => {
                    self.next();
                    node = self.call(node)?;
                }
                _ => return Some(node),
            }
        }
    }

    /// The contents of `[...]` (after the opening bracket, consuming the closing one): an expression, or an
    /// expressions list evaluating to a tuple.
    fn subscript(&mut self) -> Option<NodeId> {
        self.enter()?;
        if self.peek() == Tok::RBracket {
            // `x[]` is a syntax error.
            return None;
        }
        let first = self.expr()?;
        let mut is_tuple = false;
        let mut elements = vec![first];
        while self.peek() == Tok::Comma {
            self.next();
            is_tuple = true;
            if self.peek() == Tok::RBracket {
                break;
            }
            elements.push(self.expr()?);
        }
        self.expect(Tok::RBracket)?;
        self.leave();
        Some(if is_tuple { self.tuple(elements) } else { first })
    }

    /// A tuple display node, folded into a constant if only made of constants (as the compiler does).
    fn tuple(&mut self, elements: Vec<NodeId>) -> NodeId {
        if elements.iter().all(|&e| matches!(self.nodes[e], Node::Const(_))) {
            let items: Vec<Py<PyAny>> = elements
                .iter()
                .map(|&e| match &self.nodes[e] {
                    Node::Const(c) => c.clone_ref(self.py),
                    _ => unreachable!(),
                })
                .collect();
            // (infallible for a vector of objects)
            let tuple = PyTuple::new(self.py, items).expect("tuple creation");
            self.push(Node::Const(tuple.into_any().unbind()))
        } else {
            self.push(Node::Tuple(elements))
        }
    }

    /// The arguments of a call (after the opening parenthesis, consuming the closing one).
    fn call(&mut self, func: NodeId) -> Option<NodeId> {
        self.enter()?;
        let mut args = Vec::new();
        let mut kwargs: Vec<(Py<PyString>, NodeId)> = Vec::new();
        loop {
            if self.peek() == Tok::RParen {
                self.next();
                break;
            }
            // keyword argument: NAME '=' expr
            if let Tok::Name(name) = self.peek()
                && self.peek_second() == Tok::Equal
            {
                // (`None`, `True` and `False` can't be assigned to, a syntax error)
                if matches!(name, "None" | "True" | "False") {
                    return None;
                }
                self.pos += 2;
                let value = self.expr()?;
                // (a repeated keyword is a syntax error)
                if kwargs
                    .iter()
                    .any(|(k, _)| k.bind(self.py).to_str().is_ok_and(|k| k == name))
                {
                    return None;
                }
                kwargs.push((PyString::intern(self.py, name).unbind(), value));
                match self.next() {
                    Tok::Comma => {}
                    Tok::RParen => break,
                    _ => return None,
                }
                continue;
            }
            // positional argument (a syntax error after a keyword one; starred ones can't be tokenized)
            if !kwargs.is_empty() {
                return None;
            }
            args.push(self.expr()?);
            match self.next() {
                Tok::Comma => {}
                Tok::RParen => break,
                _ => return None,
            }
        }
        self.leave();
        Some(self.push(Node::Call { func, args, kwargs }))
    }

    fn constant(&mut self, value: Bound<'py, PyAny>) -> NodeId {
        self.push(Node::Const(value.unbind()))
    }

    fn number(&mut self, negative: bool) -> Option<NodeId> {
        let value: Bound<'py, PyAny> = match self.next() {
            Tok::Int(text) => {
                let c_text = CString::new(text).ok()?;
                // SAFETY: a valid nul-terminated string of decimal digits; returns a new reference or null.
                unsafe {
                    Bound::from_owned_ptr_or_opt(
                        self.py,
                        ffi::PyLong_FromString(c_text.as_ptr(), std::ptr::null_mut(), 10),
                    )
                }
                .or_else(|| {
                    PyErr::take(self.py);
                    None
                })?
            }
            Tok::Float(text) => {
                let py_text = PyString::new(self.py, text);
                // SAFETY: `PyFloat_FromString` accepts a str object; returns a new reference or null.
                unsafe { Bound::from_owned_ptr_or_opt(self.py, ffi::PyFloat_FromString(py_text.as_ptr())) }.or_else(
                    || {
                        PyErr::take(self.py);
                        None
                    },
                )?
            }
            _ => return None,
        };
        let value = if negative {
            // What the AST optimizer folds `-<number>` into:
            // SAFETY: returns a new reference or null (with an exception set).
            unsafe { Bound::from_owned_ptr_or_opt(self.py, ffi::PyNumber_Negative(value.as_ptr())) }.or_else(|| {
                PyErr::take(self.py);
                None
            })?
        } else {
            value
        };
        Some(self.constant(value))
    }

    fn atom(&mut self) -> Option<NodeId> {
        match self.peek() {
            Tok::Name(name) => {
                self.next();
                Some(match name {
                    "None" => self.constant(self.py.None().into_bound(self.py)),
                    "True" => self.constant(PyBool::new(self.py, true).to_owned().into_any()),
                    "False" => self.constant(PyBool::new(self.py, false).to_owned().into_any()),
                    _ => self.push(Node::Name(PyString::intern(self.py, name).unbind())),
                })
            }
            Tok::Int(_) | Tok::Float(_) => self.number(false),
            Tok::Minus => {
                self.next();
                // Only the (constant folded) negative number literals:
                match self.peek() {
                    Tok::Int(_) | Tok::Float(_) => self.number(true),
                    _ => None,
                }
            }
            Tok::Str(contents) => {
                self.next();
                let value = if all_name_chars(contents) {
                    PyString::intern(self.py, contents)
                } else {
                    PyString::new(self.py, contents)
                };
                Some(self.constant(value.into_any()))
            }
            Tok::Ellipsis => {
                self.next();
                // SAFETY: the `Ellipsis` singleton (borrowed, immortal or reference counted by `from_borrowed_ptr`).
                let ellipsis = unsafe { Bound::from_borrowed_ptr(self.py, ffi::Py_Ellipsis()) };
                Some(self.constant(ellipsis))
            }
            Tok::LParen => {
                self.next();
                self.enter()?;
                if self.peek() == Tok::RParen {
                    self.next();
                    self.leave();
                    return Some(self.tuple(Vec::new()));
                }
                let first = self.expr()?;
                let mut is_tuple = false;
                let mut elements = vec![first];
                while self.peek() == Tok::Comma {
                    self.next();
                    is_tuple = true;
                    if self.peek() == Tok::RParen {
                        break;
                    }
                    elements.push(self.expr()?);
                }
                self.expect(Tok::RParen)?;
                self.leave();
                Some(if is_tuple { self.tuple(elements) } else { first })
            }
            Tok::LBracket => {
                self.next();
                self.enter()?;
                let mut elements = Vec::new();
                while self.peek() != Tok::RBracket {
                    elements.push(self.expr()?);
                    match self.peek() {
                        Tok::Comma => {
                            self.next();
                        }
                        Tok::RBracket => {}
                        _ => return None,
                    }
                }
                self.next();
                self.leave();
                Some(self.push(Node::List(elements)))
            }
            _ => None,
        }
    }
}

/// Parse a string annotation into an `AnnotationExpression`, or return `None` if it isn't part of the supported
/// subset of expressions (see the module documentation). This never has side effects nor raises.
#[pyfunction]
pub fn _parse_annotation_expression<'py>(
    py: Python<'py>,
    source: &Bound<'py, PyString>,
) -> PyResult<Option<AnnotationExpression>> {
    let Ok(src) = source.to_str() else {
        // (e.g. lone surrogates)
        return Ok(None);
    };
    let Some(toks) = tokenize(src) else {
        return Ok(None);
    };
    let mut parser = Parser {
        py,
        toks,
        pos: 0,
        nodes: Vec::new(),
        depth: 0,
    };
    let Some(root) = parser.expr() else {
        return Ok(None);
    };
    if parser.peek() != Tok::End {
        return Ok(None);
    }
    Ok(Some(AnnotationExpression {
        nodes: parser.nodes,
        root,
        source: source.clone().unbind(),
    }))
}

// ---------------------------------------------------------------------------------------------------------------
// Evaluation context: which objects are known to be safely usable outside of the compiled code frame.

/// The objects known to behave identically whether the operations of an annotation expression (subscript, call,
/// `|`) are invoked from the frame of the compiled annotation code or not, i.e. objects whose relevant methods
/// don't depend on the calling frames (unlike, for instance, the parametrization of generic Pydantic models,
/// which inspects the calling frame to register the new class in the calling module, or functions emitting
/// warnings attributed to their caller).
///
/// Everything is matched by identity:
///
/// - `subscript_objects`: objects (`typing` special forms and aliases: `Annotated`, `Literal`, `Union`,
///   `Optional`, `List`, ...) that can be subscripted.
/// - `metaclasses` / `class_getitem_descriptors` / `class_getitem_functions`: a *class* can be subscripted if its
///   metaclass is one of `metaclasses` (using the standard class attribute access and no `__getitem__`, e.g.
///   `type`, `ABCMeta`), and if the `__class_getitem__` found in its MRO namespaces is one of
///   `class_getitem_descriptors` (e.g. the one of `Generic`), or a `classmethod` around one of
///   `class_getitem_functions` (e.g. `classmethod(GenericAlias)` as used by `collections.abc` classes), or the
///   same C function as `list.__class_getitem__` (i.e. `types.GenericAlias`, as used by every builtin generic).
/// - `or_methods`: for `left | right`, the `__or__` and `__ror__` found (if any) in the MRO namespaces of the
///   class of both operands must be among these (e.g. those of `type`, of the `typing` aliases); see also
///   `checked_union_type`.
/// - callables registered with `register_callable()` can be called (with only the given keyword arguments if
///   restricted, e.g. to avoid deprecated parameters warnings).
/// - `unsupported`: the sentinel object returned by `AnnotationExpression.evaluate()` when an operation involves
///   any other object.
#[pyclass(module = "pydantic_core._pydantic_core", name = "_AnnotationEvalContext", frozen)]
pub struct AnnotationEvalContext {
    subscript_objects: HashSet<usize>,
    metaclasses: HashSet<usize>,
    class_getitem_descriptors: HashSet<usize>,
    class_getitem_functions: HashSet<usize>,
    /// The C function behind `list.__class_getitem__` (`Py_GenericAlias`).
    generic_alias_function: Option<ffi::PyCFunction>,
    /// The `classmethod` type (by address).
    classmethod_type: usize,
    or_methods: HashSet<usize>,
    /// The union type whose `|` slot type checks operands through the `typing` module (`typing.Union` on Python
    /// 3.14+), unless they are `None`, classes, generic aliases, unions or type alias types: as this involves an
    /// import through the C API (which depends on the calling frame), only such operands are vetted for a `|`
    /// involving an instance of this type.
    checked_union_type: Option<usize>,
    /// `types.GenericAlias` (operands can be instances of subclasses).
    generic_alias_type: Py<PyType>,
    /// `typing.TypeAliasType`, if any.
    type_alias_type: Option<usize>,
    callables: std::sync::Mutex<HashMap<usize, Option<HashSet<String>>>>,
    unsupported: Py<PyAny>,
    /// Every object referenced by address above, kept alive.
    keep_alive: std::sync::Mutex<Vec<Py<PyAny>>>,
}

/// The C function of a `classmethod_descriptor` object (e.g. `list.__dict__['__class_getitem__']`), if it is one.
fn classmethod_descriptor_function(obj: &Bound<'_, PyAny>) -> Option<ffi::PyCFunction> {
    // SAFETY: the type check guarantees the `PyMethodDescrObject` layout; `d_method` points to a static
    // method definition.
    unsafe {
        if ffi::Py_TYPE(obj.as_ptr()) != std::ptr::addr_of_mut!(ffi::PyClassMethodDescr_Type) {
            return None;
        }
        let descr = obj.as_ptr().cast::<ffi::PyMethodDescrObject>();
        let method = (*descr).d_method;
        if method.is_null() {
            return None;
        }
        Some((*method).ml_meth.PyCFunction)
    }
}

#[pymethods]
impl AnnotationEvalContext {
    #[new]
    #[pyo3(signature = (*, subscript_objects, metaclasses, class_getitem_descriptors, class_getitem_functions, list_class_getitem, classmethod_type, or_methods, checked_union_type, generic_alias_type, type_alias_type, unsupported))]
    #[allow(clippy::too_many_arguments)]
    fn py_new(
        subscript_objects: Vec<Bound<'_, PyAny>>,
        metaclasses: Vec<Bound<'_, PyAny>>,
        class_getitem_descriptors: Vec<Bound<'_, PyAny>>,
        class_getitem_functions: Vec<Bound<'_, PyAny>>,
        list_class_getitem: Bound<'_, PyAny>,
        classmethod_type: Bound<'_, PyType>,
        or_methods: Vec<Bound<'_, PyAny>>,
        checked_union_type: Option<Bound<'_, PyType>>,
        generic_alias_type: Bound<'_, PyType>,
        type_alias_type: Option<Bound<'_, PyType>>,
        unsupported: Bound<'_, PyAny>,
    ) -> Self {
        let mut keep_alive: Vec<Py<PyAny>> = Vec::new();
        let mut ids = |objects: Vec<Bound<'_, PyAny>>| -> HashSet<usize> {
            objects
                .into_iter()
                .map(|o| {
                    let id = o.as_ptr() as usize;
                    keep_alive.push(o.unbind());
                    id
                })
                .collect()
        };
        let subscript_objects = ids(subscript_objects);
        let metaclasses = ids(metaclasses);
        let class_getitem_descriptors = ids(class_getitem_descriptors);
        let class_getitem_functions = ids(class_getitem_functions);
        let or_methods = ids(or_methods);
        let generic_alias_function = classmethod_descriptor_function(&list_class_getitem);
        keep_alive.push(list_class_getitem.unbind());
        let classmethod_type_id = classmethod_type.as_ptr() as usize;
        keep_alive.push(classmethod_type.into_any().unbind());
        let checked_union_type = checked_union_type.map(|tp| {
            let id = tp.as_ptr() as usize;
            keep_alive.push(tp.into_any().unbind());
            id
        });
        let type_alias_type = type_alias_type.map(|tp| {
            let id = tp.as_ptr() as usize;
            keep_alive.push(tp.into_any().unbind());
            id
        });
        Self {
            subscript_objects,
            metaclasses,
            class_getitem_descriptors,
            class_getitem_functions,
            generic_alias_function,
            classmethod_type: classmethod_type_id,
            or_methods,
            checked_union_type,
            generic_alias_type: generic_alias_type.unbind(),
            type_alias_type,
            callables: std::sync::Mutex::new(HashMap::new()),
            unsupported: unsupported.unbind(),
            keep_alive: std::sync::Mutex::new(keep_alive),
        }
    }

    /// Register a callable that annotation expressions may call directly, optionally restricted to calls only
    /// involving the given keyword arguments names.
    #[pyo3(signature = (func, allowed_keywords=None))]
    fn register_callable(
        &self,
        func: Bound<'_, PyAny>,
        allowed_keywords: Option<Bound<'_, PyFrozenSet>>,
    ) -> PyResult<()> {
        let allowed = match allowed_keywords {
            None => None,
            Some(names) => {
                let mut set = HashSet::new();
                for name in names.iter() {
                    set.insert(name.extract::<String>()?);
                }
                Some(set)
            }
        };
        let id = func.as_ptr() as usize;
        self.keep_alive.lock().expect("keep_alive lock").push(func.unbind());
        self.callables.lock().expect("callables lock").insert(id, allowed);
        Ok(())
    }

    #[getter]
    fn unsupported(&self, py: Python<'_>) -> Py<PyAny> {
        self.unsupported.clone_ref(py)
    }

    fn __traverse__(&self, visit: pyo3::PyVisit<'_>) -> Result<(), pyo3::PyTraverseError> {
        for obj in self.keep_alive.lock().expect("keep_alive lock").iter() {
            visit.call(obj)?;
        }
        visit.call(&self.generic_alias_type)?;
        visit.call(&self.unsupported)
    }
}

impl AnnotationEvalContext {
    /// Whether `target[...]` is known to be safe (see the class documentation).
    fn can_subscript(&self, py: Python<'_>, target: &Bound<'_, PyAny>) -> bool {
        if self.subscript_objects.contains(&(target.as_ptr() as usize)) {
            return true;
        }
        // A class, with a vetted metaclass (this is `PyObject_GetItem()`'s logic: no mapping/sequence slots on the
        // metaclass, then the `__class_getitem__` attribute of the class is looked up and called):
        // SAFETY: type checks and lookups on valid objects; `_PyType_Lookup` returns borrowed references.
        unsafe {
            if ffi::PyType_Check(target.as_ptr()) == 0 {
                return false;
            }
            let metaclass = ffi::Py_TYPE(target.as_ptr());
            if !self.metaclasses.contains(&(metaclass as usize)) {
                return false;
            }
            let descriptor = _PyType_Lookup(
                target.as_ptr().cast::<ffi::PyTypeObject>(),
                intern!(py, "__class_getitem__").as_ptr(),
            );
            if descriptor.is_null() {
                // (not subscriptable, unless it is `type` itself; let the code evaluation deal with it)
                return false;
            }
            if self.class_getitem_descriptors.contains(&(descriptor as usize)) {
                return true;
            }
            let descriptor = Bound::from_borrowed_ptr(py, descriptor);
            if let (Some(function), Some(generic_alias)) = (
                classmethod_descriptor_function(&descriptor),
                self.generic_alias_function,
            ) {
                // (comparing C functions addresses, as data)
                return function as usize == generic_alias as usize;
            }
            if ffi::Py_TYPE(descriptor.as_ptr()) as usize == self.classmethod_type
                && let Ok(func) = descriptor.getattr(intern!(py, "__func__"))
            {
                return self.class_getitem_functions.contains(&(func.as_ptr() as usize));
            }
            false
        }
    }

    /// Whether the `__or__`/`__ror__` methods possibly involved in `... | ...` for this operand are vetted ones.
    fn vetted_or_methods(&self, py: Python<'_>, operand: &Bound<'_, PyAny>) -> bool {
        // SAFETY: lookups on the (valid) type of a valid object; borrowed results only compared by address.
        unsafe {
            let tp = ffi::Py_TYPE(operand.as_ptr());
            for name in [intern!(py, "__or__"), intern!(py, "__ror__")] {
                let method = _PyType_Lookup(tp, name.as_ptr());
                if !method.is_null() && !self.or_methods.contains(&(method as usize)) {
                    return false;
                }
            }
        }
        true
    }

    /// Whether `operand` is accepted as is by the `|` slot of `checked_union_type` (see this attribute).
    fn unchecked_union_operand(&self, py: Python<'_>, operand: &Bound<'_, PyAny>) -> bool {
        let operand_type = operand.get_type().as_ptr() as usize;
        operand.is_none()
            || operand.is_instance_of::<PyType>()
            || operand
                .is_instance(self.generic_alias_type.bind(py).as_any())
                .unwrap_or(false)
            || Some(operand_type) == self.checked_union_type
            || (self.type_alias_type.is_some() && Some(operand_type) == self.type_alias_type)
    }

    /// Whether `left | right` is known to be safe (see the class documentation).
    fn can_or(&self, py: Python<'_>, left: &Bound<'_, PyAny>, right: &Bound<'_, PyAny>) -> bool {
        if !(self.vetted_or_methods(py, left) && self.vetted_or_methods(py, right)) {
            return false;
        }
        if let Some(union_type) = self.checked_union_type
            && (left.get_type().as_ptr() as usize == union_type || right.get_type().as_ptr() as usize == union_type)
        {
            return self.unchecked_union_operand(py, left) && self.unchecked_union_operand(py, right);
        }
        true
    }

    /// Whether `func(...)` (with these keyword arguments names) is a registered safe call.
    fn can_call(&self, py: Python<'_>, func: &Bound<'_, PyAny>, kwargs: &[(Py<PyString>, NodeId)]) -> bool {
        let callables = self.callables.lock().expect("callables lock");
        match callables.get(&(func.as_ptr() as usize)) {
            None => false,
            Some(None) => true,
            Some(Some(allowed)) => kwargs
                .iter()
                .all(|(name, _)| name.bind(py).to_str().is_ok_and(|name| allowed.contains(name))),
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Evaluation

/// The namespaces of an evaluation.
struct Namespaces<'a, 'py> {
    globalns: &'a Bound<'py, PyDict>,
    localns: &'a Bound<'py, PyDict>,
    builtins: &'a Bound<'py, PyDict>,
    context: &'a AnnotationEvalContext,
}

/// `Ok(None)` stands for "unsupported" (an operation on an object that isn't vetted).
type EvalResult<'py> = PyResult<Option<Bound<'py, PyAny>>>;

impl AnnotationExpression {
    fn eval<'py>(&self, py: Python<'py>, id: NodeId, ns: &Namespaces<'_, 'py>) -> EvalResult<'py> {
        match &self.nodes[id] {
            Node::Name(name) => {
                // `LOAD_NAME`: the locals, the globals, then the builtins (all exact dictionaries here).
                let name = name.bind(py);
                if let Some(value) = ns.localns.get_item(name)? {
                    return Ok(Some(value));
                }
                if let Some(value) = ns.globalns.get_item(name)? {
                    return Ok(Some(value));
                }
                if let Some(value) = ns.builtins.get_item(name)? {
                    return Ok(Some(value));
                }
                // What the interpreter raises (`NAME_ERROR_MSG`, and the `name` attribute used for suggestions):
                let name_str = name.to_str()?;
                let shown: String = name_str.chars().take(200).collect();
                let err = PyNameError::new_err(format!("name '{shown}' is not defined"));
                err.value(py).setattr(intern!(py, "name"), name)?;
                Err(err)
            }
            Node::Const(value) => Ok(Some(value.bind(py).clone())),
            Node::Tuple(elements) => {
                let mut items = Vec::with_capacity(elements.len());
                for &element in elements {
                    match self.eval(py, element, ns)? {
                        Some(value) => items.push(value),
                        None => return Ok(None),
                    }
                }
                Ok(Some(PyTuple::new(py, items)?.into_any()))
            }
            Node::List(elements) => {
                let mut items = Vec::with_capacity(elements.len());
                for &element in elements {
                    match self.eval(py, element, ns)? {
                        Some(value) => items.push(value),
                        None => return Ok(None),
                    }
                }
                Ok(Some(PyList::new(py, items)?.into_any()))
            }
            Node::BitOr(left, right) => {
                let Some(left) = self.eval(py, *left, ns)? else {
                    return Ok(None);
                };
                let Some(right) = self.eval(py, *right, ns)? else {
                    return Ok(None);
                };
                if !ns.context.can_or(py, &left, &right) {
                    return Ok(None);
                }
                // SAFETY: `BINARY_OP (|)` on two valid objects; returns a new reference or null with an exception.
                unsafe { Bound::from_owned_ptr_or_err(py, ffi::PyNumber_Or(left.as_ptr(), right.as_ptr())).map(Some) }
            }
            Node::Subscript(value, index) => {
                let Some(target) = self.eval(py, *value, ns)? else {
                    return Ok(None);
                };
                if !ns.context.can_subscript(py, &target) {
                    return Ok(None);
                }
                let Some(index) = self.eval(py, *index, ns)? else {
                    return Ok(None);
                };
                // (`BINARY_SUBSCR`, i.e. `PyObject_GetItem()`)
                target.get_item(index).map(Some)
            }
            Node::Call { func, args, kwargs } => {
                let Some(func) = self.eval(py, *func, ns)? else {
                    return Ok(None);
                };
                if !ns.context.can_call(py, &func, kwargs) {
                    return Ok(None);
                }
                let mut arg_values = Vec::with_capacity(args.len());
                for &arg in args {
                    match self.eval(py, arg, ns)? {
                        Some(value) => arg_values.push(value),
                        None => return Ok(None),
                    }
                }
                let kw_dict = if kwargs.is_empty() {
                    None
                } else {
                    let dict = PyDict::new(py);
                    for (name, value) in kwargs {
                        match self.eval(py, *value, ns)? {
                            Some(value) => dict.set_item(name.bind(py), value)?,
                            None => return Ok(None),
                        }
                    }
                    Some(dict)
                };
                let args_tuple = PyTuple::new(py, arg_values)?;
                func.call(args_tuple, kw_dict.as_ref()).map(Some)
            }
        }
    }
}

#[pymethods]
impl AnnotationExpression {
    /// Evaluate the expression like `eval(<its code>, globalns, localns)` would, `builtins` being the dictionary
    /// of the builtins namespace such an evaluation would use (from the `'__builtins__'` entry of the globals).
    /// The three namespaces must be exact dictionaries. Returns `context.unsupported` if an operation on an
    /// object not vetted by `context` would be needed.
    #[pyo3(signature = (globalns, localns, builtins, context, /))]
    fn evaluate<'py>(
        &self,
        py: Python<'py>,
        globalns: &Bound<'py, PyAny>,
        localns: &Bound<'py, PyAny>,
        builtins: &Bound<'py, PyAny>,
        context: &Bound<'py, AnnotationEvalContext>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let context_ref = context.get();
        let (Ok(globalns), Ok(localns), Ok(builtins)) = (
            globalns.cast_exact::<PyDict>(),
            localns.cast_exact::<PyDict>(),
            builtins.cast_exact::<PyDict>(),
        ) else {
            return Ok(context_ref.unsupported.bind(py).clone());
        };
        let ns = Namespaces {
            globalns,
            localns,
            builtins,
            context: context_ref,
        };
        match self.eval(py, self.root, &ns)? {
            Some(value) => Ok(value),
            None => Ok(context_ref.unsupported.bind(py).clone()),
        }
    }

    /// The annotation string this expression was parsed from.
    #[getter]
    fn source(&self, py: Python<'_>) -> Py<PyString> {
        self.source.clone_ref(py)
    }

    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        Ok(format!(
            "_AnnotationExpression({})",
            self.source.bind(py).repr()?.to_str()?
        ))
    }

    // (no `__traverse__`: the only objects held are the constants -- `None`, booleans, numbers, strings and tuples
    // of these -- which can't be part of a reference cycle, so instances don't need to be tracked by the GC)
}

/// Add the class and function objects to the module.
pub fn add_to_module(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<AnnotationExpression>()?;
    m.add_class::<AnnotationEvalContext>()?;
    m.add_function(wrap_pyfunction!(_parse_annotation_expression, m)?)?;
    Ok(())
}
