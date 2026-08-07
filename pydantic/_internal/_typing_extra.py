"""Logic for interacting with type annotations, mostly extensions, shims and hacks to wrap Python's typing module."""

from __future__ import annotations

import abc
import collections.abc
import operator
import re
import sys
import types
import typing
from collections.abc import Callable
from functools import partial
from inspect import Signature, signature
from keyword import iskeyword
from types import NoneType
from typing import TYPE_CHECKING, Any, ForwardRef, Generic, ParamSpec, Protocol, TypeVar, cast

import typing_extensions
from typing_extensions import deprecated, get_args, get_origin  # noqa: UP035 (for `get_args` and `get_origin`)
from typing_inspection import typing_objects
from typing_inspection.introspection import is_union_origin

from pydantic.version import version_short

from ._class_namespace import type_lookup, type_own_dict_get
from ._namespace_utils import (
    GlobalsNamespace,
    LazyLocalNamespace,
    MappingNamespace,
    NamespacesTuple,
    NsResolver,
    get_module_ns_of,
)

if sys.version_info >= (3, 14):
    import builtins

    import annotationlib

_IS_PY314 = sys.version_info >= (3, 14)

if TYPE_CHECKING:
    from pydantic import BaseModel
    from pydantic.fields import FieldInfo

# As per https://typing-extensions.readthedocs.io/en/latest/#runtime-use-of-types,
# always check for both `typing` and `typing_extensions` variants of a typing construct.
# (this is implemented differently than the suggested approach in the `typing_extensions`
# docs for performance).


_t_annotated = typing.Annotated
_te_annotated = typing_extensions.Annotated


def is_annotated(tp: Any, /) -> bool:
    """Return whether the provided argument is a `Annotated` special form.

    ```python {test="skip" lint="skip"}
    is_annotated(Annotated[int, ...])
    #> True
    ```
    """
    origin = get_origin(tp)
    return origin is _t_annotated or origin is _te_annotated


def annotated_type(tp: Any, /) -> Any | None:
    """Return the type of the `Annotated` special form, or `None`."""
    return tp.__origin__ if typing_objects.is_annotated(get_origin(tp)) else None


def unpack_type(tp: Any, /) -> Any | None:
    """Return the type wrapped by the `Unpack` special form, or `None`."""
    return get_args(tp)[0] if typing_objects.is_unpack(get_origin(tp)) else None


_classvar_re = re.compile(r'((\w+\.)?Annotated\[)?(\w+\.)?ClassVar\[')

# Note: attribute accesses on the `typing` and `types` modules (e.g. `types.UnionType`) are relatively expensive on some
# Python versions (these modules define a `__getattr__()` function, preventing the interpreter from specializing the
# accesses); the ones needed by the functions called for every annotation are bound to module-level names instead.
_UnionType = types.UnionType
_TypesGenericAlias = types.GenericAlias
_TypingGenericAlias: type[Any] = typing._GenericAlias  # pyright: ignore[reportAttributeAccessIssue]
_AnnotatedAlias: type[Any] = typing._AnnotatedAlias  # pyright: ignore[reportAttributeAccessIssue]

_STOCK_TYPING_ALIAS_TYPE_IDS: dict[int, type[Any]] = {
    id(tp): tp
    for name in (
        '_GenericAlias',
        # (deprecated in 3.14, where `Union[X, Y]` is the same as `X | Y`; not to be even looked up)
        *(('_UnionGenericAlias',) if sys.version_info < (3, 14) else ()),
        '_LiteralGenericAlias',
        '_AnnotatedAlias',
        '_CallableGenericAlias',
    )
    if (tp := typing.__dict__.get(name)) is not None and any(base is _TypingGenericAlias for base in tp.__mro__)
}
"""The (private, by id) `typing._GenericAlias` (sub)classes of the most common parameterized `typing` constructs
(`Union[...]`, `Literal[...]`, `Annotated[...]`, `ClassVar[...]`, etc), for which the functions below have fast
paths strictly equivalent to their generic logic: an object whose class is *exactly* one of these is a "real"
`typing._GenericAlias` instance (this is cheaper to check than an `isinstance()` call), it isn't a class, and
`get_origin()` returns its `__origin__` attribute (`Annotated` for `_AnnotatedAlias`).
"""

_t_classvar = typing.ClassVar
_te_classvar = typing_extensions.ClassVar
_t_literal = typing.Literal
_te_literal = typing_extensions.Literal


def is_classvar_annotation(tp: Any, /) -> bool:
    """Return whether the provided argument represents a class variable annotation.

    Although not explicitly stated by the typing specification, `ClassVar` can be used
    inside `Annotated` and as such, this function checks for this specific scenario.

    Because this function is used to detect class variables before evaluating forward references
    (or because evaluation failed), we also implement a naive regex match implementation. This is
    required because class variables are inspected before fields are collected, so we try to be
    as accurate as possible.
    """
    tp_type = type(tp)
    if tp_type is type or tp_type is _UnionType or (tp_type is _TypesGenericAlias and isinstance(tp.__origin__, type)):
        # Fast path: a (plain) class, PEP 604 union or PEP 585 generic alias (e.g. `list[str]`) is never
        # a `ClassVar` form (nor a forward reference to it):
        return False
    if tp_type is str:
        origin = None
    elif id(tp_type) in _STOCK_TYPING_ALIAS_TYPE_IDS:
        # Fast path for the common `typing` constructs, see `_STOCK_TYPING_ALIAS_TYPE_IDS`:
        origin = _t_annotated if tp_type is _AnnotatedAlias else tp.__origin__
    elif isinstance(tp, (type, _UnionType)):
        return False
    else:
        origin = get_origin(tp)

    if origin is not None:
        # `tp` is a parameterized generic alias (or similar typing construct), which can't be the bare
        # `ClassVar` special form or a (string) forward annotation, so only the origin is relevant:
        if origin is _t_classvar or origin is _te_classvar:
            return True

        if origin is _t_annotated or origin is _te_annotated:
            annotated_type = tp.__origin__
            if annotated_type is _t_classvar or annotated_type is _te_classvar:
                return True
            annotated_type_type = type(annotated_type)
            if annotated_type_type is type or annotated_type_type is _UnionType:
                # (fast path: `get_origin()` is `None`/`types.UnionType` for these most commonly annotated types)
                return False
            if (annotated_origin := get_origin(annotated_type)) is _t_classvar or annotated_origin is _te_classvar:
                return True

        return False

    if tp is _t_classvar or tp is _te_classvar:
        return True

    str_ann: str | None = None
    if tp_type is str:
        str_ann = tp
    else:
        if isinstance(tp, typing.ForwardRef):
            str_ann = tp.__forward_arg__
        if isinstance(tp, str):
            str_ann = tp

    if str_ann is not None and _classvar_re.match(str_ann):
        # stdlib dataclasses do something similar, although a bit more advanced
        # (see `dataclass._is_type`).
        return True

    return False


def is_namedtuple(tp: Any, /) -> bool:
    """Return whether the provided argument is a named tuple class.

    The class can be created using `typing.NamedTuple` or `collections.namedtuple`.
    Parametrized generic classes are *not* assumed to be named tuples.
    """
    from ._utils import lenient_issubclass  # circ. import

    return lenient_issubclass(tp, tuple) and hasattr(tp, '_fields')


# TODO In 2.12, delete this export. It is currently defined only to not break
# pydantic-settings which relies on it:
origin_is_union = is_union_origin


def is_generic_alias(tp: Any, /) -> bool:
    return isinstance(tp, (types.GenericAlias, typing._GenericAlias))  # pyright: ignore[reportAttributeAccessIssue]


# TODO: Ideally, we should avoid relying on the private `typing` constructs:
WithArgsTypes: tuple[Any, ...] = (typing._GenericAlias, types.GenericAlias, types.UnionType)  # pyright: ignore[reportAttributeAccessIssue]

# Similarly, we shouldn't rely on this `_Final` class, which is even more private than `_GenericAlias`:
typing_base: Any = typing._Final  # pyright: ignore[reportAttributeAccessIssue]


### Annotation evaluations functions:


def parent_frame_namespace(*, parent_depth: int = 2, force: bool = False) -> dict[str, Any] | None:
    """Fetch the local namespace of the parent frame where this function is called.

    Using this function is mostly useful to resolve forward annotations pointing to members defined in a local namespace,
    such as assignments inside a function. Using the standard library tools, it is currently not possible to resolve
    such annotations:

    ```python {lint="skip" test="skip"}
    from typing import get_type_hints

    def func() -> None:
        Alias = int

        class C:
            a: 'Alias'

        # Raises a `NameError: 'Alias' is not defined`
        get_type_hints(C)
    ```

    Pydantic uses this function when a Pydantic model is being defined to fetch the parent frame locals. However,
    this only allows us to fetch the parent frame namespace and not other parents (e.g. a model defined in a function,
    itself defined in another function). Inspecting the next outer frames (using `f_back`) is not reliable enough
    (see https://discuss.python.org/t/20659).

    Because this function is mostly used to better resolve forward annotations, nothing is returned if the parent frame's
    code object is defined at the module level. In this case, the locals of the frame will be the same as the module
    globals where the class is defined (see `_namespace_utils.get_module_ns_of`). However, if you still want to fetch
    the module globals (e.g. when rebuilding a model, where the frame where the rebuild call is performed might contain
    members that you want to use for forward annotations evaluation), you can use the `force` parameter.

    Args:
        parent_depth: The depth at which to get the frame. Defaults to 2, meaning the parent frame where this function
            is called will be used.
        force: Whether to always return the frame locals, even if the frame's code object is defined at the module level.

    Returns:
        The locals of the namespace, or `None` if it was skipped as per the described logic.
    """
    frame = sys._getframe(parent_depth)
    code_name = frame.f_code.co_name

    if not force and code_name == '<module>':
        # The most common case, see the same check below.
        return None

    if code_name.startswith('<generic parameters of'):
        # As `parent_frame_namespace` is mostly called in `ModelMetaclass.__new__`,
        # the parent frame can be the annotation scope if the PEP 695 generic syntax is used.
        # (see https://docs.python.org/3/reference/executionmodel.html#annotation-scopes,
        # https://docs.python.org/3/reference/compound_stmts.html#generic-classes).
        # In this case, the code name is set to `<generic parameters of MyClass>`,
        # and we need to skip this frame as it is irrelevant.
        frame = cast(types.FrameType, frame.f_back)  # guaranteed to not be `None`

    # note, we don't copy frame.f_locals here (or during the last return call), because we don't expect the namespace to be
    # modified down the line if this becomes a problem, we could implement some sort of frozen mapping structure to enforce this.
    if force:
        return frame.f_locals

    # If either of the following conditions are true, the class is defined at the top module level.
    # To better understand why we need both of these checks, see
    # https://github.com/pydantic/pydantic/pull/10113#discussion_r1714981531.
    if frame.f_back is None or frame.f_code.co_name == '<module>':
        return None

    return frame.f_locals


_FORWARD_REF_SLOTS = (
    '__forward_arg__',
    '__forward_code__',
    '__forward_evaluated__',
    '__forward_value__',
    '__forward_is_argument__',
    '__forward_is_class__',
    '__forward_module__',
)

_WALKED_ALIAS_TYPES: tuple[Any, ...] = (_TypesGenericAlias, _TypingGenericAlias, _UnionType)
"""The types whose arguments are recursed into by the private `typing._eval_type()` function."""


if sys.version_info >= (3, 14):

    def _typing_eval_signature_matches() -> bool:
        """Return whether the private `typing._eval_type()` function has the (keyword) parameters `_eval_string()`
        relies on to reproduce the `typing.evaluate_forward_ref()` logic on Python 3.14 (guarding against internal
        changes, in which case the plain `typing` module logic is used).
        """
        try:
            code = typing._eval_type.__code__  # pyright: ignore[reportAttributeAccessIssue]
            evaluate = annotationlib.ForwardRef.evaluate
        except AttributeError:  # pragma: no cover
            return False
        params = code.co_varnames[: code.co_argcount + code.co_kwonlyargcount]
        return callable(evaluate) and {
            'recursive_guard',
            'format',
            'owner',
            'parent_fwdref',
            'prefer_fwd_module',
        }.issubset(params)

else:

    def _typing_eval_signature_matches() -> bool:
        """Return whether the private `typing._type_check()` and `typing._eval_type()` functions have the
        (keyword) parameters `_eval_string()` relies on to reproduce the `typing.ForwardRef._evaluate()` logic
        on Python < 3.14 (guarding against internal changes, in which case the plain `typing` module logic is used).
        """
        try:
            eval_type_code = typing._eval_type.__code__  # pyright: ignore[reportAttributeAccessIssue]
            type_check_code = typing._type_check.__code__  # pyright: ignore[reportAttributeAccessIssue]
        except AttributeError:  # pragma: no cover
            return False
        eval_type_params = eval_type_code.co_varnames[: eval_type_code.co_argcount + eval_type_code.co_kwonlyargcount]
        type_check_params = type_check_code.co_varnames[
            : type_check_code.co_argcount + type_check_code.co_kwonlyargcount
        ]
        return (
            'recursive_guard' in eval_type_params
            # (explicitly passed -- as `ForwardRef._evaluate()` does -- on 3.13+, see also `_eval_type()` below):
            and (eval_type_params[3:4] == ('type_params',) or sys.version_info < (3, 13))
            and {'is_argument', 'allow_special_forms'}.issubset(type_check_params)
        )


_GENERIC_ALIAS_IS_TYPE = isinstance(list[int], type)
"""On Python 3.10, `isinstance(<types.GenericAlias instance>, type)` is `True`."""


def _is_walk_invariant_alias(alias: Any, /) -> bool:
    """Return whether the alias (a `typing` generic alias, a `types.GenericAlias` or `types.UnionType` instance,
    see `_WALKED_ALIAS_TYPES`) would be left unchanged (or equal, see below) by the private `typing._eval_type()`
    function.

    This function (used during forward references evaluation, *after* the code evaluation, on the type checked
    result) recurses into the arguments of such aliases -- `Literal` included -- evaluating any `ForwardRef`
    argument (on Python 3.11+, also string arguments of `types.GenericAlias` instances) and reconstructs the
    alias if any argument changed (in the `==` sense) after evaluation. On Python 3.11+, `types.GenericAlias`
    instances are always reconstructed by subscripting their origin, and wrapped with `Unpack` if unpacked;
    still, the ones *not* unpacked and with unchanged arguments end up equal.
    """
    alias_type = type(alias)
    if alias_type is _UnionType:
        is_literal = False
    elif alias_type is _TypesGenericAlias or isinstance(alias, _TypesGenericAlias):
        if getattr(alias, '__unpacked__', False):
            return False
        is_literal = False
    else:
        origin = alias.__origin__
        is_literal = origin is _t_literal or origin is _te_literal
    for arg in alias.__args__:  # Note: for `Annotated` forms, `__args__` is a 1-tuple with the annotated type.
        arg_type = type(arg)
        if arg_type is type:
            # A plain class, by far the most common case (this is a cheaper check than the -- strictly
            # equivalent in this case -- `isinstance()` calls below).
            continue
        if arg_type is str:
            # Literal values are left as-is:
            if is_literal:
                continue
            return False
        if isinstance(arg, type) and not (_GENERIC_ALIAS_IS_TYPE and isinstance(arg, _TypesGenericAlias)):
            continue
        if isinstance(arg, str):
            if is_literal:
                continue
            return False
        if arg_type is _UnionType or arg_type is _TypesGenericAlias or id(arg_type) in _STOCK_TYPING_ALIAS_TYPE_IDS:
            # (cheaper check than the -- strictly equivalent in this case -- `isinstance()` calls below)
            if not _is_walk_invariant_alias(arg):
                return False
            continue
        if isinstance(arg, ForwardRef) or (isinstance(arg, _WALKED_ALIAS_TYPES) and not _is_walk_invariant_alias(arg)):
            return False
        # Anything else (`None`, other literal values, type variables, etc.) is left as-is.
    return True


if sys.version_info >= (3, 14):

    def _is_typing_eval_invariant(value: Any, /) -> bool:
        """Return whether the `typing` module logic to evaluate forward references (`typing.evaluate_forward_ref()`)
        would leave `value` -- the result of the `annotationlib.ForwardRef.evaluate()` call -- unchanged.

        Namely (on Python 3.14), this call is followed by:

        1. the conversion of a string value to a `ForwardRef` instance (evaluated by the next step),
        2. a `typing._eval_type(value, globalns, localns, ...)` call, evaluating `ForwardRef` instances and
           traversing generic aliases and unions (see `_is_walk_invariant_alias()`); any other object is left as-is
           (unlike on older Python versions, the value is *not* type checked).

        (`None` is converted to `NoneType` by Pydantic afterwards, and is expected to be already handled).
        """
        value_type = type(value)
        # Fast paths first, by exact type (cheaper to check than the -- strictly equivalent in these
        # cases -- `isinstance()` calls of the general logic below):
        if value_type is type:
            # A plain class, by far the most common case:
            return True
        if (
            value_type is _UnionType
            or value_type is _TypesGenericAlias
            or id(value_type) in _STOCK_TYPING_ALIAS_TYPE_IDS
        ):
            return _is_walk_invariant_alias(value)

        if isinstance(value, type):
            # (no generic alias is a `type` instance on this Python version)
            return True
        if isinstance(value, _WALKED_ALIAS_TYPES):
            return _is_walk_invariant_alias(value)
        return not isinstance(value, (str, ForwardRef))

else:

    def _is_typing_eval_invariant(value: Any, /) -> bool:
        """Return whether the `typing` module logic to evaluate forward references (`typing.ForwardRef._evaluate()`)
        would leave `value` -- the result of the code evaluation of the forward reference -- unchanged.

        Namely (on every supported Python version up to 3.13), the code evaluation is followed by:

        1. a `typing._type_check(value, <message>, is_argument=False, allow_special_forms=True)` call (arguments as
           per the `ForwardRef` instances created by `_make_class_forward_ref()`), converting `None` to `NoneType`
           (expected to be already done) and strings to `ForwardRef` instances, and raising a `TypeError` for a couple
           of objects: tuples, `Generic`, `Protocol` (bare or parameterized), bare special forms (e.g. `Union`)
           and non callable objects on Python 3.10.
        2. a `typing._eval_type(<type checked value>, globalns, localns, ...)` call, see `_is_walk_invariant_alias()`.

        All in all, the value is provably left as-is if it doesn't contain any forward reference nor string object,
        and as such this is the case for classes, type variables, generic aliases and unions without forward references
        (i.e. almost always). This is conservative (e.g. bare `ClassVar` special forms are in fact allowed) but simple.
        """
        value_type = type(value)
        # Fast paths first, by exact type (cheaper to check than the -- strictly equivalent in these
        # cases -- `isinstance()` calls of the general logic below):
        if value_type is type:
            # A plain class, by far the most common case:
            return value is not Generic and value is not Protocol  # pyright: ignore[reportUnnecessaryComparison]
        if value_type is _UnionType or value_type is _TypesGenericAlias:
            return _is_walk_invariant_alias(value)
        if id(value_type) in _STOCK_TYPING_ALIAS_TYPE_IDS:
            origin = value.__origin__
            return origin is not Generic and origin is not Protocol and _is_walk_invariant_alias(value)

        if isinstance(value, type):
            if _GENERIC_ALIAS_IS_TYPE and isinstance(value, _TypesGenericAlias):
                return _is_walk_invariant_alias(value)
            return value is not Generic and value is not Protocol  # pyright: ignore[reportUnnecessaryComparison]
        if isinstance(value, _TypesGenericAlias):
            return _is_walk_invariant_alias(value)
        if isinstance(value, _TypingGenericAlias):
            origin = value.__origin__
            return origin is not Generic and origin is not Protocol and _is_walk_invariant_alias(value)
        return isinstance(value, (TypeVar, ParamSpec))


def _raise_evaluation_error(exc: TypeError, value: Any) -> typing.NoReturn:
    """Add a note to (or on Python 3.10, wrap) the `TypeError` raised during the evaluation of `value`, and raise.

    To be called while handling the exception.
    """
    if 'Unable to evaluate type annotation' in str(exc):
        raise  # noqa: PLE0704

    # In most cases, value is a `ForwardRef`, otherwise the `TypeError` would have been raised when the annotation
    # was defined (at least on Python < 3.14). However, in rare cases, the `TypeError` can also appear when evaluating nested
    # parts of the annotation (e.g. `list["1 + 'a'"]`).
    if isinstance(value, ForwardRef):
        message = f'Unable to evaluate type annotation {value.__forward_arg__!r}.'
    else:
        message = f'Unable to evaluate type annotation {value!r}.'
    if sys.version_info >= (3, 11):
        exc.add_note(message)
        raise  # noqa: PLE0704
    else:
        raise TypeError(message) from exc


_RECURSION_ERROR_NOTE = (
    "If you made use of an implicit recursive type alias (e.g. `MyType = list['MyType']), "
    'consider using PEP 695 type aliases instead. For more details, refer to the documentation: '
    f'https://pydantic.dev/docs/validation/{version_short()}/concepts/types/#named-recursive-types'
)
"""The note added to a `RecursionError` raised during the evaluation of a type hint.

This is done inline where the exception is caught, *without any Python-level call* as the handler may itself run
without any recursion headroom left: `e.add_note(_RECURSION_ERROR_NOTE); raise` (a C method; from Python 3.12 on, C
calls don't count towards the recursion limit) and on Python 3.10 -- where instantiating a new exception, or even
comparing `sys.version_info` with a tuple, would be such a call -- `e.args = (<first arg + note>, *e.args[1:]); raise`
(hence the plain boolean `_EXCEPTION_NOTES_SUPPORTED` to test)."""

_EXCEPTION_NOTES_SUPPORTED = sys.version_info >= (3, 11)
"""Whether `BaseException.add_note()` exists, as a plain boolean (see `_RECURSION_ERROR_NOTE`)."""


# Compiling a forward reference string into a code object is relatively expensive, and the same annotation
# strings are compiled over and over (e.g. `'int | None'` in a module with many models using
# `from __future__ import annotations`): `ForwardRef` instances can't be shared (as they hold the evaluation
# state on Python < 3.14, where code is eagerly compiled by `ForwardRef.__init__()`; as they only lazily compile
# code on evaluation on Python 3.14+). Instead, we cache the (immutable) code objects, exactly as compiled by
# the `ForwardRef` class:

_forward_ref_codes: dict[str, Any] = {}
"""The code objects by annotation string (or, until actual code is needed, their `_AnnotationExpression`, see below)."""
_FORWARD_REF_CODES_MAX_SIZE = 4096
"""Annotation strings normally come from source code and are thus naturally bounded, but avoid
unbounded growth with programmatically generated annotations (the cache is simply reset when full,
to not add any cost to cache hits).
"""


def _get_forward_ref_code(arg: str, /) -> types.CodeType:
    """Get the (cached) code object of the `arg` forward reference string, as compiled by the `ForwardRef` class.

    If it fails to compile, the `SyntaxError` from the `ForwardRef` class propagates on every call.
    """
    code = _forward_ref_codes.get(arg)
    if type(code) is not types.CodeType:
        # (not cached yet, or cached as an `_AnnotationExpression` -- see below -- while actual code is now needed)
        code = ForwardRef(arg, is_argument=False, is_class=True).__forward_code__  # pyright: ignore[reportAssignmentType]
        if len(_forward_ref_codes) >= _FORWARD_REF_CODES_MAX_SIZE:
            _forward_ref_codes.clear()
        _forward_ref_codes[arg] = code
    return code  # pyright: ignore[reportReturnType]


# Better, on CPython, `pydantic-core` can parse the usual annotation expressions (names, subscripts, `|` unions,
# calls such as `Field(...)`, constants, ...) into `_AnnotationExpression` objects, whose evaluation gives exactly
# what the evaluation of the compiled code gives, in a fraction of the time it takes to only compile such code
# (see the `annotation_expr` module of `pydantic-core` for the exact subset of expressions and the conditions
# under which such an evaluation is known to be equivalent; whenever it isn't, code is compiled and evaluated).
# These parsed expressions are cached in place of code objects in `_forward_ref_codes` (an entry being replaced
# by the code object if it turns out to be needed, e.g. to create a `ForwardRef` instance for an unresolvable
# annotation).

try:
    from pydantic_core._pydantic_core import _AnnotationEvalContext, _parse_annotation_expression
except ImportError:  # pragma: no cover
    _AnnotationEvalContext: Any = None
    _parse_annotation_expression: Any = None

_annotation_eval_context: Any = None
"""The `_AnnotationEvalContext` (the objects vetted for a direct evaluation), created on first use."""

_UNSUPPORTED_EVALUATION = object()
"""The sentinel value of evaluations that require the compiled code."""

_annotation_callables: list[tuple[Any, frozenset[str] | None]] = []
"""The callables registered with `register_annotation_callable()` (kept to create the context)."""


def register_annotation_callable(func: Any, allowed_keywords: frozenset[str] | None = None) -> None:
    """Register a callable known to behave identically whether it is called from the frame of compiled annotation
    code or directly (it doesn't inspect the calling frames, e.g. by emitting warnings -- if only for some keyword
    arguments, `allowed_keywords` restricts the direct calls to these), so that annotation expressions involving
    it (e.g. `Annotated[int, Field(gt=0)]`) can be evaluated without compiling code.
    """
    _annotation_callables.append((func, allowed_keywords))
    if _annotation_eval_context is not None:
        _annotation_eval_context.register_callable(func, allowed_keywords)


def _standard_class_access_metaclass(metaclass: type[Any], /) -> bool:
    """Whether classes with this metaclass use the standard class attribute access, and can't be subscripted
    through the metaclass (i.e. subscripting such a class only involves its `__class_getitem__()` class method).
    """
    type_namespace = type.__dict__
    return (
        type_lookup(metaclass, '__getattribute__', None) is type_namespace['__getattribute__']
        and type_lookup(metaclass, '__getattr__', None) is None
        and type_lookup(metaclass, '__getitem__', None) is None
        and type_lookup(metaclass, '__class_getitem__', None) is type_namespace.get('__class_getitem__')
    )


def _create_annotation_eval_context() -> Any:
    """Create the `_AnnotationEvalContext`: the objects for which the operations found in annotation expressions
    (subscript, call, `|`) are vetted to not depend on the calling frame (see the `annotation_expr` module of
    `pydantic-core`), all from the standard library and the `typing` machinery (including `typing_extensions`),
    plus the registered callables (see `register_annotation_callable()`).
    """
    global _annotation_eval_context

    # `typing` special forms (`Union`, `Optional`, `Literal`, `Annotated`, `ClassVar`, ...) and special aliases
    # (`List`, `Dict`, `Callable`, ...): subscripting them only involves the `typing` module logic.
    form_types = tuple(
        {
            getattr(module, name)
            for module in (typing, typing_extensions)
            for name in ('_SpecialForm', '_SpecialGenericAlias')
            if isinstance(getattr(module, name, None), type)
        }
    )
    # (`type[X]` is special cased by the subscript operation itself, `type` having no `__class_getitem__`)
    subscript_objects: dict[int, Any] = {id(type): type}
    for module in (typing, typing_extensions):
        for value in vars(module).values():
            if (
                isinstance(value, form_types)
                and type(value).__module__ in ('typing', 'typing_extensions')
                and 'Deprecated' not in type(value).__name__
            ):
                subscript_objects.setdefault(id(value), value)

    metaclasses = {
        id(metaclass): metaclass
        for metaclass in (
            type,
            abc.ABCMeta,
            type(Protocol),
            type(typing_extensions.Protocol),
            *filter(None, (getattr(module, '_TypedDictMeta', None) for module in (typing, typing_extensions))),
        )
        if _standard_class_access_metaclass(metaclass)
    }

    # `Generic.__class_getitem__` (inherited by generic classes) where implemented in Python (the C implementation
    # of Python 3.12+ imports `typing` on each call through the C API, and this involves the globals of the calling
    # frame, which an import hook could look at), and the `Annotated` class of older versions:
    class_getitem_descriptors = [Generic.__dict__['__class_getitem__']] if sys.version_info < (3, 12) else []
    for module in (typing, typing_extensions):
        annotated = getattr(module, 'Annotated', None)
        if isinstance(annotated, type) and '__class_getitem__' in annotated.__dict__:
            class_getitem_descriptors.append(annotated.__dict__['__class_getitem__'])
    # `__class_getitem__ = classmethod(GenericAlias)` (or the `collections.abc.Callable` variant):
    class_getitem_functions: list[Any] = [types.GenericAlias]
    if isinstance(callable_alias := getattr(collections.abc, '_CallableGenericAlias', None), type):
        class_getitem_functions.append(callable_alias)

    # The `__or__`/`__ror__` methods of classes (`type`), `typing` generic aliases and special forms (but not those
    # of type variables and alike: implemented in C on Python 3.12+, they import `typing` on each call, see above):
    or_methods: dict[int, Any] = {}
    for sample in (
        int,
        int | str,
        list[int],
        *((TypeVar('T'), ParamSpec('P')) if sys.version_info < (3, 12) else ()),
        typing.List[int],  # noqa: UP006
        typing.Union,
        typing.Optional[int],  # noqa: UP045
        typing.Literal[1],
        typing_extensions.Literal[1],
        typing_extensions.ReadOnly,
    ):
        for base in type(sample).__mro__:
            if base.__module__ in ('builtins', 'types', 'typing', 'typing_extensions'):
                for name in ('__or__', '__ror__'):
                    if (method := base.__dict__.get(name)) is not None:
                        or_methods.setdefault(id(method), method)

    context = _AnnotationEvalContext(
        subscript_objects=list(subscript_objects.values()),
        metaclasses=list(metaclasses.values()),
        class_getitem_descriptors=class_getitem_descriptors,
        class_getitem_functions=class_getitem_functions,
        list_class_getitem=list.__dict__['__class_getitem__'],
        classmethod_type=classmethod,
        or_methods=list(or_methods.values()),
        # On Python 3.14+, `types.UnionType.__or__()` type checks unusual operands (e.g. `int | str | 'Fwd'`)
        # through a C API import of `typing`, which involves the calling frame:
        checked_union_type=types.UnionType if sys.version_info >= (3, 14) else None,
        generic_alias_type=types.GenericAlias,
        type_alias_type=getattr(typing, 'TypeAliasType', None),
        unsupported=_UNSUPPORTED_EVALUATION,
    )
    for func, allowed_keywords in _annotation_callables:
        context.register_callable(func, allowed_keywords)
    _annotation_eval_context = context
    return context


def _builtins_dict(globalns: dict[str, Any], /) -> dict[str, Any] | None:
    """The dictionary used as the builtins namespace by code evaluated with these globals, if this doesn't involve
    anything unusual: an existing `'__builtins__'` entry (`eval()` adds one otherwise), being the `builtins`
    module (or another one) or a dictionary exactly (used as is). `None` otherwise.
    """
    builtins_ns = globalns.get('__builtins__')
    builtins_ns_type = type(builtins_ns)
    if builtins_ns_type is types.ModuleType:
        builtins_ns = builtins_ns.__dict__
        builtins_ns_type = type(builtins_ns)
    return builtins_ns if builtins_ns_type is dict else None  # pyright: ignore[reportReturnType]


def _get_evaluation_recipe(arg: str, /) -> Any:
    """Get the (cached) `_AnnotationExpression` of the `arg` annotation string if it can be parsed as such (and
    if `pydantic-core` provides this), or else its (cached) code object (see `_get_forward_ref_code()`).
    """
    recipe = _forward_ref_codes.get(arg)
    if recipe is None:
        if _parse_annotation_expression is None or (recipe := _parse_annotation_expression(arg)) is None:
            return _get_forward_ref_code(arg)
        if len(_forward_ref_codes) >= _FORWARD_REF_CODES_MAX_SIZE:
            _forward_ref_codes.clear()
        _forward_ref_codes[arg] = recipe
    return recipe


def _evaluate_recipe(recipe: Any, globalns: Any, localns: Any) -> Any:
    """Evaluate an `_AnnotationExpression` (see `_get_evaluation_recipe()`) if the namespaces are the usual exact
    dictionaries, like the evaluation of the code of the annotation with these would. Returns
    `_UNSUPPORTED_EVALUATION` if the code evaluation has to be used instead.
    """
    if type(localns) is dict and type(globalns) is dict and (builtins_ns := _builtins_dict(globalns)) is not None:
        return recipe.evaluate(
            globalns, localns, builtins_ns, _annotation_eval_context or _create_annotation_eval_context()
        )
    return _UNSUPPORTED_EVALUATION


if (
    sys.version_info < (3, 14)
    and tuple(ForwardRef.__slots__) == _FORWARD_REF_SLOTS
    and _typing_eval_signature_matches()
):
    # On Python < 3.14, fresh `ForwardRef` instances are created from the cached code objects, matching
    # exactly what `ForwardRef.__init__()` does. The `__slots__` check above guards against any change
    # in the `ForwardRef` internal structure.
    # Knowing about this internal structure also allows for a way faster evaluation of these forward
    # references, see `_eval_string()`.

    def _forward_ref_from_code(arg: str, code: types.CodeType, /) -> ForwardRef:
        """Create a new `ForwardRef(arg, is_argument=False, is_class=True)` instance, from already compiled code."""
        fwd_ref = object.__new__(ForwardRef)
        fwd_ref.__forward_arg__ = arg
        fwd_ref.__forward_code__ = code
        fwd_ref.__forward_evaluated__ = False
        fwd_ref.__forward_value__ = None
        fwd_ref.__forward_is_argument__ = False
        fwd_ref.__forward_is_class__ = True
        fwd_ref.__forward_module__ = None
        return fwd_ref

    def _make_class_forward_ref(arg: str, /) -> ForwardRef:
        """Create a new `ForwardRef(arg, is_argument=False, is_class=True)` instance.

        Like `typing.get_type_hints()`, assume the arg can be in any context, hence the
        `is_argument` and `is_class` values.
        """
        return _forward_ref_from_code(arg, _get_forward_ref_code(arg))

    _NOT_FOUND = object()
    """Sentinel for name lookups."""

    _simple_annotation_forms: dict[str, tuple[str, bool] | None] = {}
    """The annotation strings classified so far by `_simple_annotation_form()` (bounded like `_forward_ref_codes`)."""

    def _simple_annotation_form(arg: str, /) -> tuple[str, bool] | None:
        """Return (and cache) `(name, optional)` if `arg` is a plain name (e.g. `'str'`, `'Model'`), optionally
        followed by `' | None'` -- the two most common annotation string forms, or `None` for any other expression.

        For these forms, `_eval_code()` looks up the name as per the `LOAD_NAME` semantics used by evaluated
        code -- in the locals, the globals and the builtins referenced by the globals -- instead of compiling
        (costly) and evaluating code. Only ASCII names are considered (identifiers are NFKC-normalized by the
        parser), keywords excluded (like `__debug__`, they compile to something else than a name lookup).
        """
        optional = False
        if arg.isidentifier():
            name = arg
        elif arg.endswith(' | None') and (name := arg[:-7]).isidentifier():
            optional = True
        else:
            name = None
        if name is None or not name.isascii() or iskeyword(name) or name == '__debug__':
            form = None
        else:
            form = (name, optional)
        if len(_simple_annotation_forms) >= _FORWARD_REF_CODES_MAX_SIZE:
            _simple_annotation_forms.clear()
        _simple_annotation_forms[arg] = form
        return form

    def _lookup_builtin(globalns: dict[str, Any], name: str, /) -> Any:
        """Look up `name` in the builtins namespace used by code evaluated with `globalns` as globals (having a
        `'__builtins__'` entry), as per the `LOAD_NAME` semantics, or `_NOT_FOUND` (also for unusual builtins).
        """
        builtins_ns = globalns['__builtins__']
        if type(builtins_ns) is types.ModuleType:
            builtins_ns = builtins_ns.__dict__
        if type(builtins_ns) is dict:
            return builtins_ns.get(name, _NOT_FOUND)
        return _NOT_FOUND

    def _optional_class(value: Any, /) -> Any:
        """Return exactly what the evaluation of `<expr.> | None` returns for `value` (the evaluated left operand)
        if cheaply possible: for classes whose metaclass doesn't override the operator, this is the `type.__or__()`
        slot (creating a `types.UnionType` instance, which can't fail nor depend on the calling frame). For anything
        else (e.g. type variables, `typing` constructs, instances), return `_NOT_FOUND` (the code evaluation must
        be used).
        """
        value_type = type(value)
        if value_type is not type and (
            not issubclass(value_type, type)
            or getattr(value_type, '__or__', None) is not _TYPE_OR
            or getattr(value_type, '__ror__', None) is not _TYPE_ROR
        ):
            return _NOT_FOUND
        return operator.or_(value, None)

    _TYPE_OR = type.__or__
    _TYPE_ROR = type.__ror__

    def _eval_string(
        arg: str,
        globalns: GlobalsNamespace | None,
        localns: MappingNamespace | None,
        type_params: tuple[Any, ...] | None,
        lenient: bool,
    ) -> tuple[Any, bool]:
        """Evaluate the `arg` string annotation.

        This is equivalent to `_eval_type_with_notes(_make_class_forward_ref(arg), globalns, localns, type_params)`
        (with `NameError`s turned into a `(<forward ref>, False)` return value if `lenient`), where the string
        is evaluated by the `typing` module through a `ForwardRef` instance (`ForwardRef._evaluate()`): the
        compiled code is evaluated, and the result is type checked and recursively traversed to evaluate nested
        forward references. As these last two (relatively costly) steps are a no-op for the vast majority of
        annotations, the code evaluation is performed first, and they are skipped whenever possible (see
        `_is_typing_eval_invariant()`), or else performed the same way on the evaluated value. The code
        evaluation itself is replaced by what it amounts to for the most common and simple forms of annotations
        (see `_simple_annotation_form()`).
        """
        if type_params or globalns is None or localns is None:
            # Type parameters (only provided when evaluating functions type hints, e.g. for validated function calls)
            # affect scoping in different ways depending on the Python version, and missing namespaces are specially
            # handled by `ForwardRef._evaluate()`:
            fwd_ref = _forward_ref_from_code(arg, _get_forward_ref_code(arg))
            try:
                return _eval_type_with_notes(fwd_ref, globalns, localns, type_params), True
            except NameError:
                if lenient:
                    return fwd_ref, False
                raise

        try:
            return _eval_code(arg, None, None, globalns, localns, type_params), True
        except NameError:
            if lenient:
                # (the code is compiled and cached by now: undefined names always go through the code evaluation)
                return _forward_ref_from_code(arg, _get_forward_ref_code(arg)), False
            raise

    def _eval_forward_ref(
        fwd_ref: ForwardRef,
        globalns: GlobalsNamespace | None,
        localns: MappingNamespace | None,
        type_params: tuple[Any, ...] | None,
    ) -> Any:
        """Same as `_eval_type_with_notes()`, for a `ForwardRef` instance value.

        Instances usable in any context (as created by `_make_class_forward_ref()`, e.g. as returned by
        `try_eval_type()` for an annotation which failed to evaluate) are evaluated like string annotations
        (see `_eval_string()`), including when it comes to the evaluation state `ForwardRef._evaluate()`
        keeps on the instance on this Python version.
        """
        if (
            type_params
            or globalns is None
            or localns is None
            or fwd_ref.__forward_module__ is not None
            or fwd_ref.__forward_is_class__ is not True
            or fwd_ref.__forward_is_argument__ is not False
        ):
            return _eval_type_with_notes(fwd_ref, globalns, localns, type_params)
        return _eval_code(fwd_ref.__forward_arg__, fwd_ref.__forward_code__, fwd_ref, globalns, localns, type_params)

    def _eval_code(
        arg: str,
        code: types.CodeType | None,
        fwd_ref: ForwardRef | None,
        globalns: GlobalsNamespace,
        localns: MappingNamespace,
        type_params: tuple[Any, ...] | None,
    ) -> Any:
        """Evaluate the code of a class forward reference (see `_eval_string()`; type parameters are assumed to be
        empty), as `ForwardRef._evaluate()` does through the private `typing._eval_type()` function (`fwd_ref`
        being the instance if it already exists; `code` being `None` if the `arg` string of a new forward
        reference isn't compiled yet, in which case the code evaluation is replaced by what it amounts to for
        the plain and optional name forms, see `_simple_annotation_form()`).
        """
        try:
            if type(localns) is LazyLocalNamespace:
                localns = localns.data
            if fwd_ref is not None and fwd_ref.__forward_evaluated__ and localns is globalns:
                return fwd_ref.__forward_value__
            value = _NOT_FOUND
            if code is None:
                form: tuple[str, bool] | None
                if (form := _simple_annotation_forms.get(arg, _NOT_FOUND)) is _NOT_FOUND:  # pyright: ignore[reportAssignmentType]
                    form = _simple_annotation_form(arg)
                if form is not None and type(localns) is dict and type(globalns) is dict and '__builtins__' in globalns:
                    # What the code evaluation comes down to for these forms (see `_simple_annotation_form()`);
                    # exact dictionaries as namespaces have no lookup customization (`eval()` requires the globals
                    # to have a `'__builtins__'` entry, and adds one otherwise):
                    name, optional = form
                    value = localns.get(name, _NOT_FOUND)
                    if value is _NOT_FOUND:
                        value = globalns.get(name, _NOT_FOUND)
                        if value is _NOT_FOUND:
                            value = _lookup_builtin(globalns, name)  # pyright: ignore[reportArgumentType]
                    if optional and value is not _NOT_FOUND:
                        value = _optional_class(value)
                if value is _NOT_FOUND:
                    # Any other expression, an undefined name (the genuine `NameError` is to be raised) or unusual
                    # namespaces: evaluate the (parsed once) expression if possible, or the (compiled once) code.
                    code = _get_evaluation_recipe(arg)
                    if type(code) is not types.CodeType:
                        value = _evaluate_recipe(code, globalns, localns)
                        if value is _UNSUPPORTED_EVALUATION:
                            value = _NOT_FOUND
                            code = _get_forward_ref_code(arg)
            if value is _NOT_FOUND:
                value = eval(code, globalns, localns)  # pyright: ignore[reportArgumentType]
            if value is None:
                value = NoneType
            if not _is_typing_eval_invariant(value):
                # The value requires the complete `typing` module logic (e.g. it contains nested forward references),
                # i.e. what `ForwardRef._evaluate()` does after the code evaluation:
                value = typing._type_check(  # pyright: ignore[reportAttributeAccessIssue]
                    value,
                    'Forward references must evaluate to types.',
                    is_argument=False,
                    allow_special_forms=True,
                )
                if sys.version_info >= (3, 13):
                    value = typing._eval_type(  # pyright: ignore[reportAttributeAccessIssue]
                        value, globalns, localns, type_params, recursive_guard=frozenset((arg,))
                    )
                else:
                    value = typing._eval_type(  # pyright: ignore[reportAttributeAccessIssue]
                        value, globalns, localns, recursive_guard=frozenset((arg,))
                    )
        except TypeError as e:
            _raise_evaluation_error(
                e, fwd_ref if fwd_ref is not None else _forward_ref_from_code(arg, _get_forward_ref_code(arg))
            )
        except RecursionError as e:  # (see `_RECURSION_ERROR_NOTE`)
            if _EXCEPTION_NOTES_SUPPORTED:
                e.add_note(_RECURSION_ERROR_NOTE)
            else:
                e.args = (f'{e.args[0]}\n{_RECURSION_ERROR_NOTE}', *e.args[1:])
            raise
        if fwd_ref is not None:
            fwd_ref.__forward_value__ = value
            fwd_ref.__forward_evaluated__ = True
        return value

    def _eval_evaluated(
        value: Any,
        globalns: GlobalsNamespace | None,
        localns: MappingNamespace | None,
        type_params: tuple[Any, ...] | None,
    ) -> Any:
        """Same as `_eval_type_with_notes()`, for values other than forward references (skipping the `typing`
        module logic whenever possible).
        """
        if type_params or (isinstance(value, _WALKED_ALIAS_TYPES) and not _is_walk_invariant_alias(value)):
            return _eval_type_with_notes(value, globalns, localns, type_params)
        return value

elif sys.version_info >= (3, 14) and sys.version_info < (3, 15) and _typing_eval_signature_matches():
    # On Python 3.14, string annotations are similarly evaluated by the `typing` module through an
    # (`annotationlib`) `ForwardRef` instance: `typing.evaluate_forward_ref()` calls `ForwardRef.evaluate()`
    # (for a forward reference without module, owner nor closure information and when namespaces but no type
    # parameters are provided -- which is how they are created and evaluated here -- plain names are directly
    # looked up in the namespaces and the `builtins` module; other expressions have their (lazily compiled) code
    # evaluated), and the result is then recursively traversed by the private `typing._eval_type()` function to
    # evaluate nested forward references. `_eval_string()` does the same, without the cost of the `ForwardRef`
    # indirections, and skipping this last (relatively costly) step whenever it is provably a no-op (see
    # `_is_typing_eval_invariant()`).

    def _make_class_forward_ref(arg: str, /) -> ForwardRef:
        """Create a new `ForwardRef(arg, is_argument=False, is_class=True)` instance.

        Like `typing.get_type_hints()`, assume the arg can be in any context, hence the
        `is_argument` and `is_class` values.
        """
        return ForwardRef(arg, is_argument=False, is_class=True)

    def _eval_string(
        arg: str,
        globalns: GlobalsNamespace | None,
        localns: MappingNamespace | None,
        type_params: tuple[Any, ...] | None,
        lenient: bool,
    ) -> tuple[Any, bool]:
        """Evaluate the `arg` string annotation.

        This is equivalent to `_eval_type_with_notes(_make_class_forward_ref(arg), globalns, localns, type_params)`
        (with `NameError`s turned into a `(<forward ref>, False)` return value if `lenient`), see above.
        """
        if type_params is not None or globalns is None or localns is None:
            # Type parameters (only provided when evaluating functions type hints, e.g. for validated function
            # calls) and missing namespaces are specially handled by `ForwardRef.evaluate()`:
            fwd_ref = _make_class_forward_ref(arg)
            try:
                return _eval_type_with_notes(fwd_ref, globalns, localns, type_params), True
            except NameError:
                if lenient:
                    return fwd_ref, False
                raise

        try:
            if type(localns) is LazyLocalNamespace:
                localns = localns.data
            # What `ForwardRef(arg, is_class=True).evaluate(globals=globalns, locals=localns)` does:
            if arg.isidentifier() and not iskeyword(arg):
                if arg in localns:
                    value = localns[arg]
                elif arg in globalns:
                    value = globalns[arg]
                elif hasattr(builtins, arg):
                    value = getattr(builtins, arg)
                elif lenient:
                    return _make_class_forward_ref(arg), False
                else:
                    raise NameError(f"name '{arg:.200}' is not defined", name=arg)
            else:
                code = _get_evaluation_recipe(arg)
                if (
                    type(code) is types.CodeType
                    or (value := _evaluate_recipe(code, globalns, localns)) is _UNSUPPORTED_EVALUATION
                ):
                    value = eval(_get_forward_ref_code(arg), globalns, localns)  # pyright: ignore[reportArgumentType]
        except NameError:
            if lenient:
                return _make_class_forward_ref(arg), False
            raise
        except TypeError as e:
            _raise_evaluation_error(e, _make_class_forward_ref(arg))
        except RecursionError as e:  # (see `_RECURSION_ERROR_NOTE`)
            e.add_note(_RECURSION_ERROR_NOTE)
            raise
        if value is None:
            return NoneType, True
        if _is_typing_eval_invariant(value):
            return value, True

        # The value requires the complete `typing` module logic (e.g. it contains nested forward references),
        # i.e. what `typing.evaluate_forward_ref()` does after the `ForwardRef.evaluate()` call:
        fwd_ref = _make_class_forward_ref(arg)
        if isinstance(value, str):
            value = _make_class_forward_ref(value)
            value.__forward_code__  # noqa: B018, for compatibility, `typing` eagerly compiles the code in this case.
        try:
            value = typing._eval_type(  # pyright: ignore[reportAttributeAccessIssue]
                value,
                globalns,
                localns,
                None,  # type_params
                recursive_guard=frozenset((arg,)),
                format=annotationlib.Format.VALUE,
                owner=None,
                parent_fwdref=fwd_ref,
            )
        except NameError:
            if lenient:
                return fwd_ref, False
            raise
        except TypeError as e:
            _raise_evaluation_error(e, fwd_ref)
        except RecursionError as e:  # (see `_RECURSION_ERROR_NOTE`)
            e.add_note(_RECURSION_ERROR_NOTE)
            raise
        return NoneType if value is None else value, True

    def _eval_forward_ref(
        fwd_ref: ForwardRef,
        globalns: GlobalsNamespace | None,
        localns: MappingNamespace | None,
        type_params: tuple[Any, ...] | None,
    ) -> Any:
        """Same as `_eval_type_with_notes()`, for a `ForwardRef` instance value.

        Instances usable in any context and without any module, owner nor closure information (as created by
        `_make_class_forward_ref()`, e.g. as returned by `try_eval_type()` for an annotation which failed to
        evaluate) are evaluated like string annotations (see `_eval_string()`).
        """
        if (
            type_params is not None
            or globalns is None
            or localns is None
            or fwd_ref.__forward_module__ is not None
            or fwd_ref.__owner__ is not None
            or fwd_ref.__globals__ is not None
            or fwd_ref.__cell__ is not None
            or fwd_ref.__extra_names__ is not None
            or fwd_ref.__forward_is_class__ is not True
            or fwd_ref.__forward_is_argument__ is not False
        ):
            return _eval_type_with_notes(fwd_ref, globalns, localns, type_params)
        return _eval_string(fwd_ref.__forward_arg__, globalns, localns, None, False)[0]

    def _eval_evaluated(
        value: Any,
        globalns: GlobalsNamespace | None,
        localns: MappingNamespace | None,
        type_params: tuple[Any, ...] | None,
    ) -> Any:
        """Same as `_eval_type_with_notes()`, for values other than forward references (skipping the `typing`
        module logic whenever possible).
        """
        if type_params or (isinstance(value, _WALKED_ALIAS_TYPES) and not _is_walk_invariant_alias(value)):
            return _eval_type_with_notes(value, globalns, localns, type_params)
        return value

else:

    def _make_class_forward_ref(arg: str, /) -> ForwardRef:
        """Create a new `ForwardRef(arg, is_argument=False, is_class=True)` instance.

        Like `typing.get_type_hints()`, assume the arg can be in any context, hence the
        `is_argument` and `is_class` values.
        """
        return ForwardRef(arg, is_argument=False, is_class=True)

    def _eval_string(
        arg: str,
        globalns: GlobalsNamespace | None,
        localns: MappingNamespace | None,
        type_params: tuple[Any, ...] | None,
        lenient: bool,
    ) -> tuple[Any, bool]:
        """Evaluate the `arg` string annotation.

        This is equivalent to `_eval_type_with_notes(_make_class_forward_ref(arg), globalns, localns, type_params)`
        (with `NameError`s turned into a `(<forward ref>, False)` return value if `lenient`).
        """
        fwd_ref = _make_class_forward_ref(arg)
        try:
            return _eval_type_with_notes(fwd_ref, globalns, localns, type_params), True
        except NameError:
            if lenient:
                return fwd_ref, False
            raise

    def _eval_evaluated(
        value: Any,
        globalns: GlobalsNamespace | None,
        localns: MappingNamespace | None,
        type_params: tuple[Any, ...] | None,
    ) -> Any:
        """Same as `_eval_type_with_notes()`, for values other than forward references."""
        return _eval_type_with_notes(value, globalns, localns, type_params)

    def _eval_forward_ref(
        fwd_ref: ForwardRef,
        globalns: GlobalsNamespace | None,
        localns: MappingNamespace | None,
        type_params: tuple[Any, ...] | None,
    ) -> Any:
        """Same as `_eval_type_with_notes()`, for a `ForwardRef` instance value."""
        return _eval_type_with_notes(fwd_ref, globalns, localns, type_params)


def _type_convert(arg: Any) -> Any:
    """Convert `None` to `NoneType` and strings to `ForwardRef` instances.

    This is a vendored version of the private `typing._type_convert()` function. When
    evaluating a type, `ForwardRef._evaluate()` ends up being called, and is
    responsible for making this conversion. However, we still have to apply
    it for the first argument passed to our type evaluation functions, similarly
    to the `typing.get_type_hints()` function.
    """
    if arg is None:
        return NoneType
    if isinstance(arg, str):
        return _make_class_forward_ref(arg)
    return arg


if sys.version_info >= (3, 14):

    def safe_get_annotations(obj: Any) -> dict[str, Any]:
        """Get the annotations for the provided object, accounting for potential deferred forward references.

        Starting with Python 3.14, accessing the `__annotations__` attribute might raise a `NameError` if
        a referenced symbol isn't defined yet. In this case, we return the annotation in the *forward ref*
        format.

        As on older Python versions, the returned dictionary may be the actual annotations dictionary of a class,
        and must not be mutated.
        """
        if isinstance(obj, type):
            # Classes defined in a module using `from __future__ import annotations` (or created dynamically)
            # have their annotations stored in their `__dict__`, and this is what `annotationlib` looks up first
            # (through the `type.__annotations__` descriptor), returning a copy. Only the annotate function
            # machinery requires the complete logic:
            ann = obj.__dict__.get('__annotations__')
            if type(ann) is dict:
                return ann
        return annotationlib.get_annotations(obj, format=annotationlib.Format.FORWARDREF)

else:

    def safe_get_annotations(obj: Any) -> dict[str, Any]:
        """Get the annotations for the provided object, accounting for potential deferred forward references.

        Starting with Python 3.14, accessing the `__annotations__` attribute might raise a `NameError` if
        a referenced symbol isn't defined yet. In this case, we return the annotation in the *forward ref*
        format.
        """
        if isinstance(obj, type):
            return obj.__dict__.get('__annotations__', {})
        else:
            return getattr(obj, '__annotations__', {})


def get_model_type_hints(
    model_class: type[BaseModel],
    *,
    ns_resolver: NsResolver | None = None,
) -> dict[str, tuple[Any, bool]]:
    """Collect annotations from a Pydantic model class, including those from parent classes.

    Args:
        model_class: The Pydantic model class to inspect.
        ns_resolver: A namespace resolver instance to use. Defaults to an empty instance.

    Returns:
        A dictionary mapping annotation names to a two-tuple: the first element is the evaluated
        type or the original annotation if a `NameError` occurred, the second element is a boolean
        indicating if whether the evaluation succeeded.
    """
    hints: dict[str, Any] | dict[str, tuple[Any, bool]] = {}
    ns_resolver = ns_resolver or NsResolver()

    for base in reversed(model_class.__mro__[:-1]):
        # Inlined version of `safe_get_annotations()` for classes:
        ann = type_own_dict_get(base, '__annotations__', None)
        if _IS_PY314 and type(ann) is not dict:
            # For Python 3.14, we could also use `Format.VALUE` and pass the globals/locals
            # from the ns_resolver, but we want to be able to know which specific field failed
            # to evaluate:
            ann = safe_get_annotations(base)

        if not ann:
            continue

        with ns_resolver.push(base):
            base_model_fields: dict[str, FieldInfo] | None = type_own_dict_get(base, '__pydantic_fields__', None)
            # The namespaces only depend on the types stack (unchanged in this block), so they are only
            # fetched once, and only if at least one annotation needs to be evaluated (e.g. all the
            # annotations of a parent model might be fields):
            types_namespace: NamespacesTuple | None = None

            for name, value in ann.items():
                if name.startswith('_'):
                    if types_namespace is None:
                        types_namespace = ns_resolver.types_namespace

                    # For private attributes, we only need the annotation to detect the `ClassVar` special form.
                    # For this reason, we still try to evaluate it, but we also catch any possible exception (on
                    # top of the `NameError`s caught in `try_eval_type`) that could happen so that users are free
                    # to use any kind of forward annotation for private fields (e.g. circular imports, new typing
                    # syntax, etc).
                    try:
                        hints[name] = try_eval_type(value, types_namespace.globals, types_namespace.locals)
                    except Exception:
                        hints[name] = (value, False)
                elif base_model_fields is not None and name in base_model_fields:
                    # Avoid unnecessarily evaluating annotations from parent models, as we'll end up
                    # copying the `FieldInfo` instance from it anyway if we need to.
                    # We use the `annotation` attribute here, but in reality could put anything here,
                    # As we are guaranteed to not make use of it:
                    hints[name] = (base_model_fields[name].annotation, True)
                else:
                    if types_namespace is None:
                        types_namespace = ns_resolver.types_namespace

                    hints[name] = try_eval_type(value, types_namespace.globals, types_namespace.locals)

    return hints


def get_cls_type_hints(
    obj: type[Any],
    *,
    ns_resolver: NsResolver | None = None,
) -> dict[str, Any]:
    """Collect annotations from a class, including those from parent classes.

    Args:
        obj: The class to inspect.
        ns_resolver: A namespace resolver instance to use. Defaults to an empty instance.
    """
    hints: dict[str, Any] = {}
    ns_resolver = ns_resolver or NsResolver()

    for base in reversed(obj.__mro__):
        # For Python 3.14, we could also use `Format.VALUE` and pass the globals/locals
        # from the ns_resolver, but we want to be able to know which specific field failed
        # to evaluate:
        ann = safe_get_annotations(base)

        if not ann:
            continue

        with ns_resolver.push(base):
            globalns, localns = ns_resolver.types_namespace
            for name, value in ann.items():
                hints[name] = eval_type(value, globalns, localns)
    return hints


def try_eval_type(
    value: Any,
    globalns: GlobalsNamespace | None = None,
    localns: MappingNamespace | None = None,
) -> tuple[Any, bool]:
    """Try evaluating the annotation using the provided namespaces.

    Args:
        value: The value to evaluate. If `None`, it will be replaced by `type[None]`. If an instance
            of `str`, it will be converted to a `ForwardRef`.
        localns: The global namespace to use during annotation evaluation.
        globalns: The local namespace to use during annotation evaluation.

    Returns:
        A two-tuple containing the possibly evaluated type and a boolean indicating
            whether the evaluation succeeded or not.
    """
    if type(value) is str:
        return _eval_string(value, globalns, localns, None, True)

    value = _type_convert(value)
    try:
        if isinstance(value, ForwardRef):
            return _eval_forward_ref(value, globalns, localns, None), True
        return _eval_evaluated(value, globalns, localns, None), True
    except NameError:
        return value, False


def eval_type(
    value: Any,
    globalns: GlobalsNamespace | None = None,
    localns: MappingNamespace | None = None,
    type_params: tuple[Any, ...] | None = None,
) -> Any:
    """Evaluate the annotation using the provided namespaces.

    This function relies on our vendored `typing._eval_type()` function, and provide better error messages
    if possible.

    Args:
        value: The value to evaluate (will be converted to `NoneType` if `None`, and to a `ForwardRef` instance if a string).
        localns: The global namespace to use during annotation evaluation.
        globalns: The local namespace to use during annotation evaluation.
        type_params: The type params belonging to the object being evaluated.
    """
    if type(value) is str:
        return _eval_string(value, globalns, localns, type_params, False)[0]
    value = _type_convert(value)
    if not isinstance(value, ForwardRef):
        return _eval_evaluated(value, globalns, localns, type_params)
    return _eval_forward_ref(value, globalns, localns, type_params)


def _eval_type_with_notes(
    value: Any,
    globalns: GlobalsNamespace | None = None,
    localns: MappingNamespace | None = None,
    type_params: tuple[Any, ...] | None = None,
) -> Any:
    """Same as `eval_type()`, but expects `_type_convert()` to already be applied on the value."""
    try:
        return _eval_type(value, globalns, localns, type_params)
    except TypeError as e:
        _raise_evaluation_error(e, value)
    except RecursionError as e:  # (see `_RECURSION_ERROR_NOTE`)
        if _EXCEPTION_NOTES_SUPPORTED:
            e.add_note(_RECURSION_ERROR_NOTE)
        else:
            e.args = (f'{e.args[0]}\n{_RECURSION_ERROR_NOTE}', *e.args[1:])
        raise


@deprecated(
    '`eval_type_lenient()` is deprecated, use `try_eval_type()` instead.',
    category=None,
)
def eval_type_lenient(
    value: Any,
    globalns: GlobalsNamespace | None = None,
    localns: MappingNamespace | None = None,
) -> Any:  # pragma: no cover
    ev, _ = try_eval_type(value, globalns, localns)
    return ev


# `_eval_type()` is a wrapper around the private `typing._eval_type()` function (evaluating all forward references for a
# given type), adapted to work for all supported Python versions.
# Because the `eval()` call performed during `ForwardRef` evaluation is faster with an exact `dict` as locals (no
# `__getitem__()` Python calls for every -- most of the time missing -- name), lazy local namespaces are flattened first.

if sys.version_info >= (3, 14):

    def _eval_type(
        value: Any,
        globalns: GlobalsNamespace | None = None,
        localns: MappingNamespace | None = None,
        type_params: tuple[Any, ...] | None = None,
    ) -> Any:
        if type(localns) is LazyLocalNamespace:
            localns = localns.data
        # Starting in 3.14, `_eval_type()` does *not* apply `_type_convert()`
        # anymore. This means the `None` -> `NoneType` conversion does not apply:
        evaluated = typing._eval_type(  # type: ignore
            value,
            globalns,
            localns,
            type_params=type_params,
            # This is relevant when evaluating types from `TypedDict` classes, where string annotations
            # are automatically converted to `ForwardRef` instances with a module set. In this case,
            # Our `globalns` is irrelevant and we need to indicate `typing._eval_type()` that it should
            # infer it from the `ForwardRef.__forward_module__` attribute instead (`typing.get_type_hints()`
            # does the same). Note that this would probably be unnecessary if we properly iterated over the
            # `__orig_bases__` for TypedDicts in `get_cls_type_hints()`:
            prefer_fwd_module=True,
        )
        if evaluated is None:
            evaluated = NoneType
        return evaluated

elif sys.version_info >= (3, 13):

    def _eval_type(
        value: Any,
        globalns: GlobalsNamespace | None = None,
        localns: MappingNamespace | None = None,
        type_params: tuple[Any, ...] | None = None,
    ) -> Any:
        if type(localns) is LazyLocalNamespace:
            localns = localns.data
        return typing._eval_type(  # type: ignore
            value, globalns, localns, type_params=type_params
        )

else:

    def _eval_type(
        value: Any,
        globalns: GlobalsNamespace | None = None,
        localns: MappingNamespace | None = None,
        type_params: tuple[Any, ...] | None = None,
    ) -> Any:
        if type(localns) is LazyLocalNamespace:
            localns = localns.data
        return typing._eval_type(  # type: ignore
            value, globalns, localns
        )


def signature_no_eval(f: Callable[..., Any]) -> Signature:
    """Get the signature of a callable without evaluating any annotations."""
    if sys.version_info >= (3, 14):
        from annotationlib import Format

        return signature(f, annotation_format=Format.FORWARDREF)
    else:
        return signature(f)


def get_function_type_hints(
    function: Callable[..., Any],
    *,
    include_keys: set[str] | None = None,
    globalns: GlobalsNamespace | None = None,
    localns: MappingNamespace | None = None,
) -> dict[str, Any]:
    """Return type hints for a function.

    This is similar to the `typing.get_type_hints` function, with a few differences:
    - Support `functools.partial` by using the underlying `func` attribute.
    - Do not wrap type annotation of a parameter with `Optional` if it has a default value of `None`
      (related bug: https://github.com/python/cpython/issues/90353, only fixed in 3.11+).
    """
    if isinstance(function, partial):
        annotations = safe_get_annotations(function.func)
    else:
        annotations = safe_get_annotations(function)

    if globalns is None:
        globalns = get_module_ns_of(function)
    type_params: tuple[Any, ...] | None = None
    if localns is None:
        # If localns was specified, it is assumed to already contain type params. This is because
        # Pydantic has more advanced logic to do so (see `_namespace_utils.ns_for_function`).
        type_params = getattr(function, '__type_params__', ())

    type_hints = {}
    for name, value in annotations.items():
        if include_keys is not None and name not in include_keys:
            continue

        type_hints[name] = eval_type(value, globalns, localns, type_params)

    return type_hints
