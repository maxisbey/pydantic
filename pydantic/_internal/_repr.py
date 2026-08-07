"""Tools to provide pretty/human-readable display of objects."""

from __future__ import annotations as _annotations

import sys
import types
import typing
from collections.abc import Callable, Collection, Generator, Iterable
from typing import TYPE_CHECKING, Any, ForwardRef, Generic, Literal, TypeAlias, Union, cast

import typing_extensions
from typing_inspection import typing_objects
from typing_inspection.introspection import is_union_origin

from . import _typing_extra

if TYPE_CHECKING:
    ReprArgs: TypeAlias = Iterable[tuple[str | None, Any]]
    RichReprResult: TypeAlias = Iterable[Any | tuple[Any] | tuple[str, Any] | tuple[str, Any, Any]]


class PlainRepr(str):
    """String class where repr doesn't include quotes. Useful with Representation when you want to return a string
    representation of something that is valid (or pseudo-valid) python.
    """

    def __repr__(self) -> str:
        return str(self)


class Representation:
    # Mixin to provide `__str__`, `__repr__`, and `__pretty__` and `__rich_repr__` methods.
    # `__pretty__` is used by [devtools](https://python-devtools.helpmanual.io/).
    # `__rich_repr__` is used by [rich](https://rich.readthedocs.io/en/stable/pretty.html).
    # (this is not a docstring to avoid adding a docstring to classes which inherit from Representation)

    __slots__ = ()

    def __repr_args__(self) -> ReprArgs:
        """Returns the attributes to show in __str__, __repr__, and __pretty__ this is generally overridden.

        Can either return:
        * name - value pairs, e.g.: `[('foo_name', 'foo'), ('bar_name', ['b', 'a', 'r'])]`
        * or, just values, e.g.: `[(None, 'foo'), (None, ['b', 'a', 'r'])]`
        """
        attrs_names = cast(Collection[str], self.__slots__)
        if not attrs_names and hasattr(self, '__dict__'):
            attrs_names = self.__dict__.keys()
        attrs = ((s, getattr(self, s)) for s in attrs_names)
        return [(a, v if v is not self else self.__repr_recursion__(v)) for a, v in attrs if v is not None]

    def __repr_name__(self) -> str:
        """Name of the instance's class, used in __repr__."""
        return self.__class__.__name__

    def __repr_recursion__(self, object: Any) -> str:
        """Returns the string representation of a recursive object."""
        # This is copied over from the stdlib `pprint` module:
        return f'<Recursion on {type(object).__name__} with id={id(object)}>'

    def __repr_str__(self, join_str: str) -> str:
        return join_str.join(repr(v) if a is None else f'{a}={v!r}' for a, v in self.__repr_args__())

    def __pretty__(self, fmt: Callable[[Any], Any], **kwargs: Any) -> Generator[Any]:
        """Used by devtools (https://python-devtools.helpmanual.io/) to pretty print objects."""
        yield self.__repr_name__() + '('
        yield 1
        for name, value in self.__repr_args__():
            if name is not None:
                yield name + '='
            yield fmt(value)
            yield ','
            yield 0
        yield -1
        yield ')'

    def __rich_repr__(self) -> RichReprResult:
        """Used by Rich (https://rich.readthedocs.io/en/stable/pretty.html) to pretty print objects."""
        for name, field_repr in self.__repr_args__():
            if name is None:
                yield field_repr
            else:
                yield name, field_repr

    def __str__(self) -> str:
        return self.__repr_str__(' ')

    def __repr__(self) -> str:
        return f'{self.__repr_name__()}({self.__repr_str__(", ")})'


class PlainFieldsRepr:
    # Mixin providing the `__repr__` and `__eq__` implementations that a (non-frozen) `@dataclasses.dataclass`
    # would generate, driven by the field names listed in the `__slots__` of the concrete class.
    # Internal record-like classes use this together with an explicit `__init__` instead of `@dataclass`,
    # purely to avoid the import-time cost of the decorator (each decorated class costs 0.2-0.5 ms to build).
    # (this is not a docstring to avoid adding a docstring to classes which inherit from it)

    __slots__ = ()

    def __repr__(self) -> str:
        args = ', '.join(f'{name}={getattr(self, name)!r}' for name in self.__slots__)
        return f'{self.__class__.__qualname__}({args})'

    def __eq__(self, other: object) -> bool:
        if other is self:
            return True
        if other.__class__ is self.__class__:
            slots = cast('tuple[str, ...]', self.__slots__)
            return dataclass_style_eq((getattr(self, name), getattr(other, name)) for name in slots)
        return NotImplemented

    __hash__ = None  # pyright: ignore[reportAssignmentType]


if sys.version_info >= (3, 13):

    def dataclass_style_eq(pairs: Iterable[tuple[Any, Any]], /) -> Any:
        """The result of the `__eq__()` a `@dataclasses.dataclass` would generate, given the -- lazily produced --
        pairs of corresponding field values of two instances of the same class (in field order).

        On this Python version, that is `self.f1 == other.f1 and self.f2 == other.f2 and ...` (`True` without
        fields): short-circuiting, i.e. returning the first falsy comparison result, or the last one as is.
        """
        iterator = iter(pairs)
        for self_value, other_value in iterator:
            result = self_value == other_value
            break
        else:
            return True
        for self_value, other_value in iterator:
            if not result:
                return result
            result = self_value == other_value
        return result

else:

    def dataclass_style_eq(pairs: Iterable[tuple[Any, Any]], /) -> Any:
        """The result of the `__eq__()` a `@dataclasses.dataclass` would generate, given the -- lazily produced --
        pairs of corresponding field values of two instances of the same class (in field order).

        On this Python version, that is `(self.f1, self.f2, ...) == (other.f1, other.f2, ...)` (a tuple
        comparison: identical elements compare equal without their `__eq__()` being called, always a `bool`).
        """
        pairs = list(pairs)
        return tuple([self_value for self_value, _ in pairs]) == tuple([other_value for _, other_value in pairs])


_SENTINEL = object()

_PLAIN_CLASS_EXCLUDED_TYPES: tuple[type[Any], ...] = (*_typing_extra.WithArgsTypes, Representation)
"""A class being an instance of one of these types doesn't take the plain class fast path in `display_as_type()`."""

# The exact types of the most common generic aliases, for which `display_as_type()` reads `__origin__`/`__args__`
# directly (this is what `get_origin()`/`get_args()` do for them) and skips the checks that can't apply to them:
_TYPES_UNION_TYPE: Any = types.UnionType  # e.g. `int | str`
_TYPES_GENERIC_ALIAS: Any = types.GenericAlias  # e.g. `list[int]`
_TYPING_GENERIC_ALIAS: Any = typing._GenericAlias  # e.g. `List[int]`  # pyright: ignore[reportAttributeAccessIssue]
_TYPING_LITERAL_ALIAS: Any = Literal[0].__class__ if Literal[0].__class__ is not _TYPING_GENERIC_ALIAS else None
# (the same class as `types.UnionType` on Python 3.14+):
_TYPING_UNION_ALIAS: Any = (
    Union[int, str].__class__ if Union[int, str].__class__ not in (_TYPING_GENERIC_ALIAS, _TYPES_UNION_TYPE) else None  # noqa: UP007
)


def display_as_type(obj: Any) -> str:
    """Pretty representation of a type, should be as close as possible to the original type definition string.

    Takes some logic from `typing._type_repr`.
    """
    obj_type = obj.__class__
    if isinstance(obj, type):
        if not isinstance(obj, _PLAIN_CLASS_EXCLUDED_TYPES) and obj is not Generic:
            # Fast path for plain classes (by far the most common case): none of the `isinstance()` checks
            # below can be true for a class, and `get_origin()` can only return `None` for them, so this is
            # what the logic below boils down to.
            return obj.__qualname__
    # Fast paths for (exact instances of) the common generic aliases and unions. None of them can be an instance
    # of the types checked below (functions, `Representation`, `ForwardRef`, `TypeAliasType`), and reading the
    # `__origin__`/`__args__` attributes is what `get_origin()`/`get_args()` do for them:
    elif obj_type is _TYPES_UNION_TYPE or obj_type is _TYPING_UNION_ALIAS:
        args = ', '.join(map(display_as_type, obj.__args__))
        return f'Union[{args}]'
    elif obj_type is _TYPING_LITERAL_ALIAS:
        args = ', '.join(map(repr, obj.__args__))
        return _display_qualname_with_args(obj, args)
    elif (obj_type is _TYPES_GENERIC_ALIAS or obj_type is _TYPING_GENERIC_ALIAS) and obj.__origin__ is not Callable:
        # (a `Callable` origin has a special `get_args()` handling; unions and literals created on older Python
        # versions may be plain `typing._GenericAlias` instances):
        origin = obj.__origin__
        if is_union_origin(origin):
            args = ', '.join(map(display_as_type, obj.__args__))
            return f'Union[{args}]'
        if typing_objects.is_literal(origin):
            args = ', '.join(map(repr, obj.__args__))
        else:
            args = ', '.join(map(display_as_type, obj.__args__))
        return _display_qualname_with_args(obj, args)

    if isinstance(obj, (types.FunctionType, types.BuiltinFunctionType)):
        return obj.__name__
    elif obj is ...:
        return '...'
    elif isinstance(obj, Representation):
        return repr(obj)
    elif isinstance(obj, ForwardRef) or typing_objects.is_typealiastype(obj):
        return str(obj)

    if not isinstance(obj, (type, _typing_extra.typing_base, _typing_extra.WithArgsTypes)):
        obj = obj.__class__

    origin = typing_extensions.get_origin(obj)
    if is_union_origin(origin):
        args = ', '.join(map(display_as_type, typing_extensions.get_args(obj)))
        return f'Union[{args}]'
    elif isinstance(obj, _typing_extra.WithArgsTypes):
        if typing_objects.is_literal(origin):
            args = ', '.join(map(repr, typing_extensions.get_args(obj)))
        else:
            args = ', '.join(map(display_as_type, typing_extensions.get_args(obj)))
        return _display_qualname_with_args(obj, args)
    elif isinstance(obj, type):
        return obj.__qualname__
    else:
        return repr(obj).replace('typing.', '').replace('typing_extensions.', '')


def _display_qualname_with_args(obj: Any, args: str) -> str:
    qualname = getattr(obj, '__qualname__', _SENTINEL)
    if qualname is _SENTINEL:
        return str(obj).replace('typing.', '').replace('typing_extensions.', '')  # handles TypeAliasType in 3.12
    return f'{qualname}[{args}]'
